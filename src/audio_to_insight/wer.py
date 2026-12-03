"""Word error rate of the machine transcripts against the reviewers' versions.

For the thesis's "precision and quality against manual work": every reviewed
transcript (a Working_On DOCX renamed ..._CORRECTED.docx) is compared with
the pipeline's own DOCX for the same recording in AI_Backup: with each
engine's, when more than one transcribed it (REC_transcript.w.docx,
REC_transcript.om.docx; one row each, `engine` says which, and the summary
never pools engines).

    python -m audio_to_insight --wer      (make wer)

Read only in Nextcloud. Both DOCX files are downloaded to a temporary folder,
reduced to their transcript text, compared, and deleted. The result, numbers
only, is written to <state>/wer.csv and summarised in the log.

What the numbers mean, honestly:
  - Reference = the reviewer's corrected text; hypothesis = the machine's.
  - Text is compared after lower-casing and removing punctuation, so the
    measure is about words, not commas.
  - Only the transcript lines count ("[00:01:02 - 00:01:05] text"): the
    header, the reviewer note and speaker labels are left out. If a reviewer
    removed the timestamps, all paragraphs are used instead and the row says
    so (`timestamps: no`); such a row also counts edits to labels.
  - A reviewer replacing a name with a study code counts as a substitution:
    WER includes de-identification edits, not only recognition errors.
  - `reviewer_copy` says whether the machine DOCX is the very one the
    reviewer was given: "yes" (the completion marker records it, and its
    SHA-1 still matches), "no" (the reviewer was given another one, e.g.
    the recording was transcribed again later, or by another engine), or
    "unknown" (output from before this was recorded). Only "yes" rows
    measure the reviewer's correction work exactly; "no" rows still measure
    that engine against the corrected text.
  - One row per engine family and recording: if AI_Backup holds an old
    plain-named DOCX next to a newer suffixed one, the reviewer's copy is
    used, else the newer one.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audio_to_insight import report

logger = logging.getLogger(__name__)

# The reviewer's rename, as people actually type it: _CORRECTED, _corrected,
# -Corrected, " corrected", CORRECTED. The original to compare against is
# always the untouched machine DOCX in AI_Backup, never the Working_On copy.
CORRECTED = report.CORRECTED  # the one name rule
# The pipeline's machine DOCX in AI_Backup: plain (before engine families,
# Whisper), .w (Whisper) or .om (Omnilingual).
MACHINE = re.compile(r"_transcript(?:\.(?P<family>w|om))?\.docx$")

COLUMNS = [
    "project",
    "participant",
    "recording",
    "corrected_file",
    "machine_file",
    "engine",
    "reviewer_copy",
    "timestamps",
    "reference_words",
    "hypothesis_words",
    "wer",
    "cer",
    "substitutions",
    "deletions",
    "insertions",
    "hits",
    "computed_at",
]


def transcript_text(docx_path: Path) -> tuple[str, bool]:
    """The transcript lines of a DOCX, and whether timestamps were found.
    Read with score.read_lines, which also knows the layouts reviewers
    produce (Word's arrow between the times, line breaks inside paragraphs,
    tables); speaker labels and the header are left out."""
    from audio_to_insight.score import read_lines

    lines = read_lines(docx_path)
    timed = bool(lines) and lines[0][0] is not None
    return "\n".join(text for _, text in lines), timed


def normalize(text: str) -> str:
    """Lower case, punctuation removed, whitespace collapsed. Any script."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(
        " " if unicodedata.category(ch).startswith(("P", "S")) else ch for ch in text
    )
    return " ".join(text.split())


def compare(reference: str, hypothesis: str) -> dict[str, Any]:
    """WER and CER of `hypothesis` against `reference` (both raw text)."""
    import jiwer

    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("the corrected transcript has no text")
    words = jiwer.process_words(ref, hyp or "<empty>")
    chars = jiwer.process_characters(ref, hyp or "<empty>")
    return {
        "reference_words": len(ref.split()),
        "hypothesis_words": len(hyp.split()),
        "wer": round(words.wer, 4),
        "cer": round(chars.cer, 4),
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
        "hits": words.hits,
    }


def pairs(
    working_entries: list[dict],
    backup_entries: list[dict],
    given: dict[str, str] | None = None,
) -> list[dict]:
    """Match each _CORRECTED DOCX in Working_On with the machine DOCX in the
    same recording folder of AI_Backup: one pair per engine family that
    transcribed it. Paths are relative to those folders. `given`: per
    recording folder, the machine DOCX the reviewer was given (from the
    completion marker, hash checked; see reviewer_copies)."""
    given = given or {}
    pipeline_docx: dict[str, list[tuple[str, str]]] = {}
    other_docx: dict[str, list[str]] = {}
    for e in backup_entries:
        path = e["Path"]
        if not path.lower().endswith(".docx") or "/" not in path:
            continue
        folder = path.rsplit("/", 1)[0]
        m = MACHINE.search(path)
        if m:
            pipeline_docx.setdefault(folder, []).append((path, m["family"] or "w"))
        else:
            other_docx.setdefault(folder, []).append(path)
    found = []
    for e in working_entries:
        path = e["Path"]
        name = path.rsplit("/", 1)[-1]
        if name.startswith(("~$", ".")):  # Word's lock files, hidden files
            continue
        if not CORRECTED.search(name) or "/" not in path:
            continue
        folder = path.rsplit("/", 1)[0]
        machines = _one_per_family(pipeline_docx.get(folder, []), given.get(folder))
        if not machines and other_docx.get(folder):
            # The predecessor script's DOCX had no _transcript suffix (Whisper).
            machines = [(min(other_docx[folder]), "w")]
        for machine, family in machines or [(None, None)]:
            if folder not in given or machine is None:
                copy = "unknown"
            else:
                copy = "yes" if machine == given[folder] else "no"
            found.append(
                {
                    "folder": folder,
                    "corrected": path,
                    "machine": machine,
                    "engine": family,
                    "reviewer_copy": copy,
                }
            )
    return sorted(found, key=lambda p: (p["folder"], p["machine"] or ""))


def _one_per_family(
    docx: list[tuple[str, str]], reviewer_got: str | None
) -> list[tuple[str, str]]:
    """One machine DOCX per engine family: the reviewer's copy if it is one
    of them, else the suffixed (newer) one rather than a plain-named one
    from before engine families. Never two rows for one family."""
    chosen: dict[str, str] = {}
    for path, family in sorted(docx):
        current = chosen.get(family)
        newer = current != reviewer_got and f".{family}.docx" in path
        if current is None or path == reviewer_got or newer:
            chosen[family] = path
    return sorted((path, family) for family, path in chosen.items())


MARKER = re.compile(r"^\.complete(?:\.(?:w|om))?\.json$")


def reviewer_copies(backup: str, folders: set[str]) -> dict[str, str]:
    """Per recording folder, the machine DOCX the reviewer was given, as the
    completion markers record it (`working_on_docx`), and only if a DOCX of
    that name with that SHA-1 is still in AI_Backup. Read only."""
    from audio_to_insight import nextcloud

    found: dict[str, str] = {}
    for folder in sorted(folders):
        try:
            entries = nextcloud.list_files(f"{backup}/{folder}") or {}
            latest = ""
            for name in entries:
                if not MARKER.match(name):
                    continue
                record = json.loads(
                    nextcloud.read_text(f"{backup}/{folder}/{name}") or "{}"
                )
                docx = record.get("working_on_docx") or {}
                entry = entries.get(docx.get("name") or "")
                sha1 = ((entry or {}).get("Hashes") or {}).get("sha1")
                when = str(record.get("completed_at") or "")
                if sha1 and sha1 == docx.get("sha1") and when >= latest:
                    found[folder], latest = f"{folder}/{docx['name']}", when
        except (nextcloud.NextcloudError, ValueError) as exc:
            logger.warning("%s: could not read its completion markers: %s", folder, exc)
    return found


def run(config) -> int:
    from audio_to_insight import nextcloud, pipeline

    nc = config.nextcloud
    nextcloud.use_password_from_env(nc.remote)
    nextcloud.check_connection(nc.remote)
    rows: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for project in pipeline.discover_projects(config):
        working = project.path("working_on")
        backup = project.path("ai_backup")
        try:
            working_entries = nextcloud.list_recordings(working)
            backup_entries = nextcloud.list_recordings(backup)
            reviewed = {p["folder"] for p in pairs(working_entries, backup_entries)}
            found = pairs(
                working_entries,
                backup_entries,
                reviewer_copies(backup, reviewed),
            )
        except nextcloud.NextcloudError as exc:
            logger.error("%s: could not list its transcripts: %s", project.name, exc)
            continue
        if not found:
            logger.info("%s: no _CORRECTED transcripts yet", project.name)
            continue
        for pair in found:
            participant, _, recording = pair["folder"].partition("/")
            if not pair["machine"]:
                logger.warning(
                    "%s: %s has no machine DOCX in AI_Backup to compare with",
                    project.name,
                    pair["corrected"],
                )
                continue
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    corrected = nextcloud.download(
                        f"{working}/{pair['corrected']}", Path(tmp) / "corrected"
                    )
                    machine = nextcloud.download(
                        f"{backup}/{pair['machine']}", Path(tmp) / "machine"
                    )
                    ref, ref_ts = transcript_text(corrected)
                    hyp, hyp_ts = transcript_text(machine)
                    scores = compare(ref, hyp)
                except Exception as exc:  # noqa: BLE001 - one bad file must not stop the rest
                    logger.warning(
                        "%s: could not compare %s: %s",
                        project.name,
                        pair["corrected"],
                        exc,
                    )
                    continue
            rows.append(
                {
                    "project": project.name,
                    "participant": participant,
                    "recording": recording,
                    "corrected_file": pair["corrected"],
                    "machine_file": pair["machine"],
                    "engine": pair["engine"],
                    "reviewer_copy": pair["reviewer_copy"],
                    "timestamps": "yes" if ref_ts and hyp_ts else "no",
                    **scores,
                    "computed_at": now,
                }
            )
            logger.info(
                "%s: %s (%s): WER %.1f%%, CER %.1f%% (%d words)",
                project.name,
                pair["folder"],
                {"w": "Whisper", "om": "Omnilingual"}.get(pair["engine"], "?"),
                scores["wer"] * 100,
                scores["cer"] * 100,
                scores["reference_words"],
            )

    out = Path(config.state_dir) / "wer.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    # One summary per engine family: never pooled across engines.
    for family in sorted({r["engine"] for r in rows}):
        mine = [r for r in rows if r["engine"] == family]
        total_words = sum(r["reference_words"] for r in mine)
        errors = sum(
            r["substitutions"] + r["deletions"] + r["insertions"] for r in mine
        )
        logger.info(
            "%s: WER over %d transcript(s), %d words: %.1f%%. Written to %s",
            {"w": "Whisper", "om": "Omnilingual"}.get(family, family),
            len(mine),
            total_words,
            100 * errors / total_words,
            out,
        )
        other = sum(1 for r in mine if r["reviewer_copy"] != "yes")
        if other:
            logger.info(
                "  %d of them compare with a DOCX the reviewer may not have "
                "been given (reviewer_copy no or unknown in the CSV)",
                other,
            )
    if not rows:
        logger.info("No corrected transcripts to compare yet. Wrote an empty %s", out)
    return 0

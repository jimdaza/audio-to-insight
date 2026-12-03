"""The run report written into each project: Processing/RUN_REPORT.txt.

Owner's decision: the team learns what a run did, and what needs a person,
from a file in the project itself. Nextcloud's own activity notifications
(and emails, if a member enabled them) announce the change, so no new
service is needed. The file is rewritten only when its content changed, so
an idle night does not notify anyone.

Contents: file names and outcomes only, never transcript text. Also the
translation check (projects with a Translated folder): corrected
transcripts without a translation yet, and translations not named by the
rule (`..._CORRECTED.docx` -> `..._TRANSLATED.docx`, flat in Translated/).
Read only: the check never moves or renames anything.
"""

from __future__ import annotations

import re
from datetime import datetime

from audio_to_insight import state

REPORT_NAME = "RUN_REPORT.txt"
_STAMP_PREFIX = "Last updated: "

# The one name rule (2026-10-30: translate.py once had a stricter one, so
# make translate-folder skipped "..._transcript corrected.docx" that the run
# translated): the run, translation by hand, the report, make wer and the
# coding evaluation all use these.
CORRECTED = re.compile(r"[ _-]?corrected\.docx$", re.IGNORECASE)
TRANSLATED = re.compile(r"_translated\.docx$", re.IGNORECASE)


def translated_name(corrected_name: str) -> str:
    """REC001_transcript corrected.docx -> REC001_transcript_TRANSLATED.docx"""
    return CORRECTED.sub("_TRANSLATED.docx", corrected_name)


def _ignored(name: str) -> bool:
    """Hidden files, Word's lock files, the template's README."""
    return name.startswith((".", "~$")) or name == state.TEMPLATE_README


def translation_check(
    working_paths: list[str], translated_paths: list[str]
) -> tuple[list[str], list[str]]:
    """(corrected transcripts without a translation, translations not named
    by the rule). Paths are relative to Working_On and Translated."""
    translated_names = {p.rsplit("/", 1)[-1].lower() for p in translated_paths}
    missing = []
    clashing = set(translation_clashes(working_paths))
    for path in working_paths:
        if path in clashing:
            continue
        name = path.rsplit("/", 1)[-1]
        if _ignored(name) or not CORRECTED.search(name):
            continue
        expected = CORRECTED.sub("_TRANSLATED.docx", name).lower()
        if expected not in translated_names:
            missing.append(path)
    misnamed = []
    for path in translated_paths:
        name = path.rsplit("/", 1)[-1]
        if _ignored(name):
            continue
        if not TRANSLATED.search(name) or "/" in path:
            misnamed.append(path)
    return sorted(missing), sorted(misnamed)


def translation_clashes(working_paths: list[str]) -> list[str]:
    """Corrected transcripts whose translation would get the same name in the
    flat Translated/ folder as another's (the same recording name for two
    participants: ID1/REC001 and ID2/REC001). Which one a translation
    belongs to cannot be told, so they are reported, not checked."""
    by_name: dict[str, list[str]] = {}
    for path in working_paths:
        name = path.rsplit("/", 1)[-1]
        if _ignored(name) or not CORRECTED.search(name):
            continue
        by_name.setdefault(CORRECTED.sub("_TRANSLATED.docx", name).lower(), []).append(
            path
        )
    return sorted(p for group in by_name.values() if len(group) > 1 for p in group)


def _failure_note(recording_path: str) -> str:
    participant, name = state.recording_identity(recording_path)
    return f"Processing/{participant}/{name}.failed.json"


def build(
    project: str,
    *,
    when: datetime,
    host: str,
    code: str | None,
    total: int,
    done_now: list[str],
    not_done: list[tuple[str, str]],
    issues: list[tuple[str, str]],
    translation: tuple[list[str], list[str]] | None,
    needs_attention: str,
    cut_off: list[tuple[str, str]] | None = None,
    uncertain: list[tuple[str, str]] | None = None,
    fallback: list[tuple[str, str]] | None = None,
    clashes: list[str] | None = None,
    translated=None,
    coded=None,
    silent: list[str] | None = None,
    transcription_only: bool = False,
) -> str:
    """The report text. The first line is the timestamp; everything after it
    decides whether the report changed."""
    lines = [
        f"{_STAMP_PREFIX}{when:%Y-%m-%d %H:%M} UTC, on {host}, code {code or '?'}",
        "",
        f"audio-to-insight run report: {project}",
        "Written by the pipeline after each run that changed something. Do not edit.",
        "",
    ]
    attention = [p for p, why in not_done if why == needs_attention]
    waiting = [(p, why) for p, why in not_done if why != needs_attention]
    done_before = total - len(done_now) - len(not_done)
    lines.append(
        f"{total} recording(s): {len(done_now)} transcribed in the last run, "
        f"{done_before} done earlier, {len(not_done)} not done"
        + (f", {len(attention)} NEED ATTENTION" if attention else "")
        + "."
    )

    def section(title: str, rows: list[str]) -> None:
        if rows:
            lines.extend(["", title, *(f"  {r}" for r in rows)])

    section(
        "NEEDS ATTENTION (failed 3 times; read the reason in the note, fix it, "
        "then delete the note to try again):",
        [f"Recordings/{p}  ->  {_failure_note(p)}" for p in attention],
    )
    section(
        "MACHINE SILENT: these have not run for this project for two days or "
        "more (switched off, asleep, or stopped; check them):",
        list(silent or []),
    )
    section("Transcribed in the last run:", [f"Recordings/{p}" for p in done_now])
    section(
        "TEXT MISSING: Whisper's length limit cut off part of these transcripts "
        "(a shorter transcription.chunk_size fixes it; see the DOCX header):",
        [f"Recordings/{p}: {what}" for p, what in cut_off or []],
    )
    section(
        "LANGUAGE UNCERTAIN: the two language detectors disagreed, or could "
        "not run, so the engine was not chosen by language (Whisper, unless "
        "the run forced one; check the language in the DOCX header):",
        [f"Recordings/{p}: {what}" for p, what in uncertain or []],
    )
    section(
        "GPU FALLBACK: the planned engine could not transcribe these, so the "
        "next one did (Omnilingual -> whispermlx -> WhisperX on the CPU, "
        "float32); the DOCX header says which:",
        [f"Recordings/{p}: {why}" for p, why in fallback or []],
    )
    section("Not done yet:", [f"Recordings/{p}: {why}" for p, why in waiting])
    section(
        "Files in Recordings that cannot be transcribed:",
        [f"Recordings/{p}: {why}" for p, why in issues],
    )
    section(
        "SAME TRANSLATION NAME: these corrected transcripts would get the same "
        "name in Translated/ (same recording name for two participants). Add "
        "the participant ID to one file name, e.g. ID2_..._CORRECTED.docx:",
        [f"Working_On/{p}" for p in clashes or []],
    )
    if translated is not None:  # translate_step.Outcome of this run
        section(
            "TRANSLATION NEEDS ATTENTION (failed 3 times; read the note in "
            "Processing/_translation/, fix it, then delete the note):",
            [f"Working_On/{p}: {why}" for p, why in translated.attention],
        )
        section(
            "Translated in the last run (into Translated/):",
            [
                f"Working_On/{p}"
                + (f" ({n} line(s) flagged: [?] or a check)" if n else "")
                for p, n in translated.translated
            ],
        )
        section(
            "Translation failed in the last run (tried again next run):",
            [f"Working_On/{p}: {why}" for p, why in translated.failed],
        )
        section(
            "In English, so not translated:",
            [f"Working_On/{p}" for p in translated.english],
        )
        section(
            "Renamed _CORRECTED, but not one word differs from the machine "
            "transcript (sent on as asked; please check it was reviewed and "
            "every name replaced by a study code):",
            [f"Working_On/{p}" for p in getattr(translated, "unchanged", [])],
        )
        if translated.note:
            section("Translation:", [translated.note])
    if coded is not None:  # coding_step.Outcome of this run
        section(
            "AI CODING NEEDS ATTENTION (failed 3 times; read the note in "
            "Processing/_coding/, fix it, then delete the note):",
            [f"{p}: {why}" for p, why in coded.attention],
        )
        section(
            "AI-coded in the last run:",
            [f"{p} ({n} coded passage(s))" for p, n in coded.coded],
        )
        if coded.qdpx:
            section(
                "New AI coding project, to import into QualCoder or MAXQDA:",
                [f"Analysis/AI_Coding/{coded.qdpx}"],
            )
        section(
            "AI coding failed in the last run (tried again next run):",
            [f"{p}: {why}" for p, why in coded.failed],
        )
        if coded.note:
            section("AI coding:", [coded.note])
    if transcription_only:
        section(
            "Transcription only:",
            [
                (
                    "translation and AI coding are off for this project "
                    "(translate_and_code: false in audio-to-insight.project; "
                    "delete that line to switch them on)"
                )
            ],
        )
    if translation is not None:
        missing, misnamed = translation
        # English needs no translation (this run's translation step says
        # which are English).
        english = set(translated.english) if translated is not None else set()
        missing = [p for p in missing if p not in english]
        section(
            "Corrected, not translated yet (expected in Translated/ as "
            "..._TRANSLATED.docx):",
            [f"Working_On/{p}" for p in missing],
        )
        section(
            "In Translated/ but not named by the rule (flat in Translated/, "
            "..._TRANSLATED.docx):",
            [f"Translated/{p}" for p in misnamed],
        )
    return "\n".join(lines) + "\n"


def changed(new: str, old: str | None) -> bool:
    """Does the report say anything new? The timestamp line is ignored."""
    if not old:
        return True

    def body(text: str) -> str:
        return "\n".join(
            line for line in text.splitlines() if not line.startswith(_STAMP_PREFIX)
        ).strip()

    return body(new) != body(old)

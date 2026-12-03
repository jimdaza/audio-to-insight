"""Completion tracking.

The original transcribe.sh treated a non-empty backup folder as "already
done":

    if [ -d "$backup_dest" ] && [ -n "$(ls -A "$backup_dest")" ]; then SKIP

The copy loop that fills that folder is not atomic. A run that died after
copying three of eight files left a folder that looks finished. The next run
skipped it, and that recording was silently lost.

Fix: a sentinel written last, after upload has succeeded, containing enough
detail to tell what produced it. Machines coordinate through lock notes in
Processing/ (pipeline.py); the old machine partitioning is gone.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import socket
import subprocess
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SENTINEL_NAME = ".complete.json"
# Families of output (engines.FAMILIES): w = Whisper, om = Omnilingual.
FAMILIES = ("w", "om")


def marker_name(family: str) -> str:
    """The completion marker an engine family leaves in AI_Backup:
    .complete.w.json or .complete.om.json. The local record keeps the
    plain SENTINEL_NAME."""
    return f".complete.{family}.json"


def family_of_marker(name: str) -> str | None:
    """Which family a marker in AI_Backup stands for. The plain .complete.json
    was written before families existed, always by Whisper."""
    if name == SENTINEL_NAME:
        return "w"
    for family in FAMILIES:
        if name == marker_name(family):
            return family
    return None


def suffixed(name: str, family: str) -> str:
    """REC001.json -> REC001.w.json; REC001_transcript.docx ->
    REC001_transcript.w.docx; .stages.json -> .stages.w.json."""
    stem, dot, ext = name.rpartition(".")
    return f"{stem}.{family}.{ext}" if dot and stem else f"{name}.{family}"


def machine_docx_names(docx_name: str, family: str) -> set[str]:
    """The names a family's machine DOCX may have in AI_Backup: suffixed, and
    for Whisper also the plain name of runs made before families existed."""
    names = {suffixed(docx_name, family)}
    if family == "w":
        names.add(docx_name)
    return names


SCHEMA_VERSION = 1


def hostname() -> str:
    """This machine's name, the same on every network. It names the lock
    notes, Processing/_machines/<name>.txt, Processing/_records/<name>/ and
    the bench rows' host. Not socket.gethostname() on a Mac: that is the
    name the network hands out (on a VPN, a name of the VPN's own), so one Mac turned into a new machine with every
    network, and its earlier names went "MACHINE SILENT" (found 2026-11-02).
    The VM's container gets the VM's own name (scripts/vm.sh)."""
    return os.environ.get("HOSTNAME_OVERRIDE") or _machine_name()


@functools.cache
def _machine_name() -> str:
    if sys.platform == "darwin":
        # The name in System Settings, General, Sharing ("Local hostname"):
        # set once, kept on every network. Letters, digits and hyphens.
        try:
            name = subprocess.run(
                ["/usr/sbin/scutil", "--get", "LocalHostName"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            name = ""
        if name:
            return name
    return socket.gethostname()


# -- Completion sentinels -----------------------------------------------------


def sentinel_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / SENTINEL_NAME


def is_complete(output_dir: str | Path) -> bool:
    """True only if a valid sentinel exists. Never infer from file presence."""
    path = sentinel_path(output_dir)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return bool(data.get("uploaded")) and data.get("schema") == SCHEMA_VERSION


def mark_complete(
    output_dir: str | Path,
    *,
    source_file: str,
    outputs: list[str],
    model: str,
    compute_type: str,
    language: str | None,
    duration_seconds: float | None,
    wall_seconds: float | None,
    git_sha: str | None = None,
    image_digest: str | None = None,
    diarized: bool = True,
    deidentified: bool = False,
    uploaded: bool = False,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the sentinel. Call this LAST, after upload succeeded.

    `uploaded=False` writes a provisional record, which `is_complete()` does not
    accept. That lets a crash between transcription and upload be retried
    without redoing the transcription.
    """
    path = sentinel_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": hostname(),
        "source_file": source_file,
        "outputs": sorted(outputs),
        "model": model,
        "compute_type": compute_type,
        "language": language,
        "duration_seconds": duration_seconds,
        "wall_seconds": wall_seconds,
        "git_sha": git_sha or os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"),
        "image_digest": image_digest,
        "diarized": diarized,
        "deidentified": deidentified,
        "uploaded": uploaded,
    }
    if extra:
        payload.update(extra)

    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True),
        encoding="utf-8",
    )
    # Atomic on POSIX: the sentinel either exists complete, or not at all.
    tmp.replace(path)
    return path


def read_sentinel(output_dir: str | Path) -> dict[str, Any] | None:
    path = sentinel_path(output_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def update_record(output_dir: str | Path, **fields: Any) -> None:
    """Add fields to the local record (atomically); they go into the
    completion marker with it (final_record)."""
    data = read_sentinel(output_dir)
    if data is None:
        return
    data.update(fields)
    path = sentinel_path(output_dir)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True),
        encoding="utf-8",
    )
    tmp.replace(path)


def sha1_of(path: str | Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pending_upload(output_dir: str | Path) -> dict[str, Any] | None:
    """A finished transcript waiting on this machine to be uploaded, or None.

    The outbox: when Nextcloud refuses an upload, the transcript is kept
    locally with its provisional record (uploaded=False) instead of being
    thrown away, and the next run uploads it without transcribing again.
    It counts only if every file the record lists is still here, including
    the local copy of the audio for Working_On.
    """
    data = read_sentinel(output_dir)
    if not data or data.get("uploaded") or data.get("schema") != SCHEMA_VERSION:
        return None
    outputs = data.get("outputs") or []
    audio = data.get("audio_file")
    if not outputs or not audio or audio not in outputs:
        return None
    folder = Path(output_dir)
    if not all((folder / name).is_file() for name in outputs):
        return None
    return data


def final_record(output_dir: str | Path) -> Path:
    """Write the confirmed record (uploaded=True) NEXT TO the sentinel.

    Uploaded to AI_Backup first; only once Nextcloud has it does
    confirm_local() make it this machine's sentinel. Otherwise a failed
    marker upload would leave this machine believing the recording is done
    while no other machine can see that.
    """
    data = read_sentinel(output_dir) or {}
    data["uploaded"] = True
    data["completed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = sentinel_path(output_dir).with_name(SENTINEL_NAME + ".final")
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True),
        encoding="utf-8",
    )
    return path


def confirm_local(output_dir: str | Path) -> None:
    """The record from final_record() becomes the local sentinel (atomic)."""
    final = sentinel_path(output_dir).with_name(SENTINEL_NAME + ".final")
    final.replace(sentinel_path(output_dir))


# -- "Working on it" notes -----------------------------------------------------
#
# Recordings are never moved. A machine announces that it is transcribing a
# recording by writing a small lock note to Processing/<ID>/<recording>.lock,
# waits a few seconds, and reads it back. If two machines raced, the server
# keeps one note; only the machine that finds its own token goes ahead. No
# machine numbers to configure: any machine can take any recording.

LOCK_STALE_HOURS = 24  # a note older than this is left over from a crash
MAX_ATTEMPTS = 3  # after this many failures a recording needs a person


def lock_note(host: str, token: str, now: datetime) -> str:
    return json.dumps(
        {"host": host, "token": token, "since": now.isoformat(timespec="seconds")},
        sort_keys=True,
    )


def parse_note(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}  # present but unreadable: still counts as present
    return data if isinstance(data, dict) else {}


def lock_is_stale(note: dict[str, Any], now: datetime) -> bool:
    """Unreadable notes count as fresh: unsure means do not take over."""
    try:
        since = datetime.fromisoformat(note["since"])
    except (KeyError, TypeError, ValueError):
        return False
    return (now - since).total_seconds() > LOCK_STALE_HOURS * 3600


def failure_note(
    previous: dict[str, Any] | None, host: str, error: str, now: datetime
) -> str:
    attempts = int((previous or {}).get("attempts", 0)) + 1
    return json.dumps(
        {
            "attempts": attempts,
            "last_host": host,
            "last_error": short_error(error),
            "last_failed_at": now.isoformat(timespec="seconds"),
            "what_to_do": (
                f"Retried automatically up to {MAX_ATTEMPTS} times. After that, "
                "fix the cause and delete this file to try again."
            ),
        },
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
    )


def short_error(error: str) -> str:
    """The gist of an error, for a note stored in Nextcloud.

    Only the first two lines, capped: full tracebacks and stderr carry system
    paths and library noise, belong in the local log, and in a shared folder
    are both clutter and the kind of content that security filters on a
    server may refuse.
    """
    lines = [line.strip() for line in str(error).strip().splitlines() if line.strip()]
    return " | ".join(lines[:2])[:300]


def needs_attention(note: dict[str, Any] | None) -> bool:
    return bool(note) and int(note.get("attempts", 0)) >= MAX_ATTEMPTS


# -- What is in Recordings? ------------------------------------------------------

# Reasons a file in Recordings will not be transcribed. Reported every run.
ISSUE_NOT_AUDIO = "not an accepted audio format"
ISSUE_EMPTY = "empty file (0 bytes)"
# Two recordings whose names differ only in the extension, case or accents
# (REC001.m4a and REC001.wav) would share one output folder, marker and
# outbox entry: the second would count as done without ever being
# transcribed. Neither is transcribed until one is renamed.
ISSUE_SAME_NAME = "same name as another recording ({}): rename one"


def output_key(path: str) -> tuple[str, str]:
    """What a recording's output folder is named by: participant and name
    without the extension, compared without case or accent differences
    (macOS treats such names as the same folder)."""
    participant, name = recording_identity(path)
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return participant, unicodedata.normalize("NFC", stem).casefold()


# Audio placed directly in Recordings, outside any participant folder, is
# transcribed too; its outputs are filed under this name (owner's request:
# do the work and organize it, rather than report and skip). The recording
# itself stays exactly where it is.
UNSORTED = "_unsorted"

# Shipped by templates/Project_Template.zip; not a recording and not a problem.
TEMPLATE_README = "README.txt"

# Notes and system files people and computers leave next to recordings. Not a
# recording and not a problem, so not reported: any README (any case, any
# extension, anywhere in Recordings) and Windows' folder files. Hidden files
# (.DS_Store and the like) are skipped anyway.
_SYSTEM_FILES = {"thumbs.db", "desktop.ini"}


def is_side_file(name: str) -> bool:
    """A README or system file that sits among the recordings."""
    lower = name.lower()
    return lower.split(".", 1)[0] == "readme" or lower in _SYSTEM_FILES


def recording_identity(path: str) -> tuple[str, str]:
    """(participant, name) for a file under Recordings, wherever it sits.

        ID1/REC001.m4a           -> ("ID1", "REC001.m4a")
        REC001.m4a               -> ("_unsorted", "REC001.m4a")
        ID1/session2/REC001.m4a  -> ("ID1", "session2__REC001.m4a")

    Deeper folders become part of the name, so two recordings with the same
    file name in different subfolders never share an output folder.
    """
    parts = path.split("/")
    if len(parts) == 1:
        return UNSORTED, parts[0]
    return parts[0], "__".join(parts[1:])


def classify_recordings(
    entries: list[dict[str, Any]], audio_formats: list[str]
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Split Recordings into what can be transcribed and what has a problem.

    Returns (transcribable entries, [(path, issue)]). Every audio file is
    transcribed wherever it sits (see recording_identity). Hidden system files
    (.DS_Store and the like) are ignored. Nothing is silently dropped: every
    other file is reported with a reason.
    """
    ok: list[dict[str, Any]] = []
    issues: list[tuple[str, str]] = []
    for entry in sorted(entries, key=lambda e: e["Path"]):
        path, name = entry["Path"], entry["Name"]
        if name.startswith("."):
            continue
        if path == TEMPLATE_README or is_side_file(name):
            continue
        if name.rsplit(".", 1)[-1].lower() not in audio_formats or "." not in name:
            issues.append((path, ISSUE_NOT_AUDIO))
        elif not entry.get("Size"):
            issues.append((path, ISSUE_EMPTY))
        else:
            ok.append(entry)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in ok:
        groups.setdefault(output_key(entry["Path"]), []).append(entry)
    clash = {
        e["Path"]: [o["Path"] for o in group if o is not e]
        for group in groups.values()
        if len(group) > 1
        for e in group
    }
    issues += [(p, ISSUE_SAME_NAME.format(", ".join(o))) for p, o in clash.items()]
    issues.sort()
    return [e for e in ok if e["Path"] not in clash], issues


# -- Should this recording be processed? --------------------------------------

PROCESS = "process"
DONE = "done"


def decide(backup_names: set[str] | None, family: str | None = None) -> str:
    """Transcribe this recording, or is it done?

    The completion marker in the recording's AI_Backup folder in Nextcloud is
    the only key (owner's decision, 2026-10-09): it is visible to every
    machine, and deleting a recording's output in Nextcloud means it is
    transcribed again. A machine's local sentinel never counts on its own.
    No marker: transcribe, and the new output replaces whatever AI_Backup
    holds, since without a marker that output was never confirmed complete (a
    crashed or botched run). Working_On is protected separately, by
    working_on_plan().

    Families (owner's decision, 2026-10-09): `family` is the engine family a
    run is forced to (make run ENGINE=omni: "om"); the recording is done only
    if that family's marker is there, so the same recording can be
    transcribed once by each engine. Without a forced engine (None), any
    marker means done: a finished recording is never redone.
    """
    found = {family_of_marker(name) for name in backup_names or ()} - {None}
    if family is None:
        return DONE if found else PROCESS
    return DONE if family in found else PROCESS


# -- What may be written to Working_On? -----------------------------------------

WO_FRESH = "fresh"  # nothing there: upload DOCX and audio
WO_REPLACE = "replace"  # only an untouched pipeline DOCX (and audio): replace DOCX
WO_LEAVE = "leave"  # a person has worked here: write nothing


def identical(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    """Are two rclone lsjson entries provably the same bytes?

    Same size and at least one shared hash type with equal values. Without a
    shared hash there is no proof, so the answer is False: unsure means the
    reviewer's file is kept.
    """
    if not a or not b or a.get("IsDir") or b.get("IsDir"):
        return False
    if a.get("Size") != b.get("Size"):
        return False
    ha, hb = a.get("Hashes") or {}, b.get("Hashes") or {}
    shared = [k for k in ha if ha.get(k) and hb.get(k)]
    return bool(shared) and all(ha[k] == hb[k] for k in shared)


def working_on_plan(
    working_on: dict[str, dict[str, Any]] | None,
    backup: dict[str, dict[str, Any]] | None,
    docx_name: str,
    audio_name: str,
    backup_docx_names: set[str] | None = None,
) -> tuple[str, str]:
    """Decide what may be written to a recording's Working_On folder.

    Reviewers edit the DOCX in place, rename it (_CORRECTED), or move it on.
    The pipeline may only ever replace a DOCX that is byte-identical to the
    copy of its own output kept in AI_Backup, checked before AI_Backup is
    replaced. Anything else means a person has worked here, and the folder is
    left exactly as it is. Returns (plan, reason).

    `backup_docx_names`: the AI_Backup names of the same engine family's
    earlier DOCX (machine_docx_names). Only a copy of that may be replaced:
    reviewers get one transcript per recording (owner's decision,
    2026-10-09), so another engine's output never replaces it, and goes to
    AI_Backup only. Default: the DOCX's own name, as before families.
    """
    if not working_on:
        return WO_FRESH, "Working_On folder is empty or absent"
    others = sorted(set(working_on) - {docx_name, audio_name})
    if others:
        return WO_LEAVE, f"reviewer files present: {', '.join(others)}"
    if docx_name not in working_on:
        return WO_LEAVE, f"{docx_name} is gone (moved or renamed by a reviewer)"
    candidates = sorted(backup_docx_names or {docx_name})
    if not any(
        identical(working_on[docx_name], (backup or {}).get(name))
        for name in candidates
    ):
        return WO_LEAVE, (
            f"{docx_name} differs from this engine's copy in AI_Backup "
            f"({', '.join(candidates)}), or cannot be proven identical: treated "
            "as edited, or as another engine's transcript"
        )
    return WO_REPLACE, f"{docx_name} is an untouched copy of the pipeline output"

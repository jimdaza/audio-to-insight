"""Nextcloud access over WebDAV, via rclone.

Why rclone and not the desktop sync client: the macOS client keeps dataless
placeholder files. Reading one can return an empty file instead of
triggering a download (this happened through Docker's file sharing layer), so
WhisperX would transcribe silence and produce a plausible-looking empty
transcript. rclone talks WebDAV
directly and has no such failure mode. It also removes the need for a
logged-in desktop session, which matters for unattended scheduled runs.

Or a folder on this Mac instead of Nextcloud (owner's decision, 2026-10-15):
`make setup` then writes an rclone `alias` remote pointing at that folder,
and every call below works on it unchanged, the read-only Recordings rule
and the reviewer protection included (tests/test_local_folder.py runs them
with the real rclone). See `local_folder`.

The one rule that matters here: `copy`, never `sync`. `sync` deletes files at
the destination that are absent from the source, which would destroy reviewer
edits in Working_On. See CLAUDE.md hard rules 2 and 3.
"""

from __future__ import annotations

import configparser
import fnmatch
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

RCLONE = "rclone"
# scripts/native.sh points AUDIO_TO_INSIGHT_RCLONE_CONF at the file named by
# RCLONE_CONF in .env; by default the repository's config/rclone.conf.
COMMON_FLAGS = [
    "--config",
    os.environ.get(
        "AUDIO_TO_INSIGHT_RCLONE_CONF",
        str(Path(__file__).resolve().parents[2] / "config" / "rclone.conf"),
    ),
]


class NextcloudError(RuntimeError):
    pass


def local_folder(remote: str, conf: str | None = None) -> str | None:
    """The folder on this Mac that `remote` stands for, if the projects live
    in a local folder (an rclone alias remote) rather than in Nextcloud."""
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(conf or COMMON_FLAGS[1], encoding="utf-8")
    except configparser.Error:
        return None
    if not parser.has_section(remote) or parser[remote].get("type") != "alias":
        return None
    return parser[remote].get("remote") or None


@dataclass
class RemoteFile:
    path: str
    name: str
    size: int
    participant_id: str

    @property
    def stem(self) -> str:
        return self.name.rsplit(".", 1)[0]


# -- Recordings are read-only --------------------------------------------------
#
# The interviews are the most valuable thing in the study and cannot be
# recreated. The pipeline only ever reads them. Every rclone call goes through
# _run(), which refuses any command that would write, move or delete under a
# protected prefix, whatever bug or caller asked for it.

_READ_ONLY: set[str] = set()

# rclone commands that change the remote. For copy/copyto only the destination
# changes; for the others every remote path given is affected.
_WRITES_DEST_ONLY = {"copy", "copyto", "rcat"}
_WRITES_ANY = {
    "move",
    "moveto",
    "sync",
    "delete",
    "deletefile",
    "purge",
    "rmdir",
    "rmdirs",
    "mkdir",
    "touch",
    "settier",
}


class ReadOnlyViolation(NextcloudError):
    """Something tried to write, move or delete a recording. Always a bug."""


def protect_read_only(prefix: str) -> None:
    """Register a remote folder (e.g. a project's Recordings) as read-only."""
    _READ_ONLY.add(prefix.rstrip("/").casefold())


def _is_protected(path: str) -> bool:
    # Without case: macOS (a projects folder on the Mac) treats
    # "recordings" and "Recordings" as one folder.
    path = path.casefold()
    prefixes = {p.casefold() for p in _READ_ONLY}
    return any(path == p or path.startswith(p + "/") for p in prefixes)


# rclone flags this module passes that take a separate value. Their values
# are not paths; without this list `--exclude *.wav` would read as one.
_VALUE_FLAGS = {
    "--config",
    "--exclude",
    "--include",
    "--max-depth",
    "--transfers",
    "--retries",
    "--dump",
    "--timeout",
    "--tpslimit",
    "--hash-type",
    "--retries-sleep",
}

# Uploads go gently: one file at a time, at most two requests a second, and
# rclone's own retries spaced out. DKFZ's Nextcloud refused bursts of parallel
# uploads with 403 in the pilot; at ~60 recordings a semester speed is moot.
GENTLE_UPLOAD = ["--transfers", "1", "--tpslimit", "2", "--retries-sleep", "10s"]
RETRY_PAUSE_SECONDS = 30


def _positional(args: list[str]) -> list[str]:
    """The path arguments of an rclone command line (after the command)."""
    out: list[str] = []
    skip = False
    for arg in args[1:]:
        if skip:
            skip = False
        elif arg in _VALUE_FLAGS:
            skip = True
        elif not arg.startswith("-"):
            out.append(arg)
    return out


def _check_write(args: list[str]) -> None:
    command = args[0]
    positional = _positional(args)
    if command in _WRITES_DEST_ONLY:
        targets = positional[-1:]
    elif command in _WRITES_ANY:
        targets = positional
    else:
        return
    for target in targets:
        if _is_protected(target):
            raise ReadOnlyViolation(
                f"Refused: rclone {command} would change {target}, which is under "
                "a read-only Recordings folder. Recordings are never written, "
                "moved or deleted."
            )


def _exec(cmd: list[str], timeout: int, input_text: str | None, what: str):
    try:
        return subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise NextcloudError(f"rclone timed out after {timeout}s: {what}") from exc


def _is_upload(args: list[str]) -> bool:
    """copy/copyto whose destination is the remote (not a download)."""
    if args[0] not in ("copy", "copyto"):
        return False
    positional = _positional(args)
    return (
        bool(positional)
        and ":" in positional[-1]
        and not positional[-1].startswith("/")
    )


_SABRE = re.compile(r"<s:(exception|message)>(.*?)</s:\1>")
# Answers rclone expects on the way to a write; not the reason it failed.
_EXPECTED = ("Exception\\NotFound", "Exception\\MethodNotAllowed")


def server_reasons(dump: str) -> list[str]:
    """Nextcloud's own error reasons from an rclone `--dump responses` log."""
    reasons: list[str] = []
    exception = ""
    for kind, text in _SABRE.findall(dump):
        if kind == "exception":
            exception = text
            continue
        if exception.endswith(_EXPECTED):
            continue
        reason = f"{exception}: {text}" if exception else text
        if reason not in reasons:
            reasons.append(reason)
    return reasons


def _run(
    args: list[str], timeout: int = 600, input_text: str | None = None
) -> subprocess.CompletedProcess:
    _check_write(args)
    if _is_upload(args):
        args = [*args, *GENTLE_UPLOAD]
    cmd = [RCLONE, *COMMON_FLAGS, *args]
    logger.debug("rclone %s", " ".join(args))
    result = _exec(cmd, timeout, input_text, args[0])

    if result.returncode != 0 and _is_upload(args) and "403" in result.stderr:
        # Nextcloud refused an upload (pilot: intermittent 403s with full
        # permissions). Try once more, one file at a time, and capture the
        # server's own reason. Response bodies only: --dump responses never
        # logs what is uploaded, and uploads have no response content.
        logger.warning(
            "Nextcloud refused an upload (403); retrying in %ds: %s",
            RETRY_PAUSE_SECONDS,
            _positional(args)[-1],
        )
        time.sleep(RETRY_PAUSE_SECONDS)
        retry = _exec(
            cmd + ["--retries", "1", "-v", "--dump", "responses"],
            timeout,
            input_text,
            args[0],
        )
        if retry.returncode == 0:
            logger.warning(
                "The upload to %s went through on the retry", _positional(args)[-1]
            )
            return retry
        reasons = server_reasons(retry.stderr)
        raise NextcloudError(
            f"rclone {args[0]} failed (exit {result.returncode}); Nextcloud refused "
            f"it again on the retry. Server's reason: "
            f"{'; '.join(reasons) or 'none given'}\n{result.stderr.strip()}"
        )

    if result.returncode != 0:
        raise NextcloudError(
            f"rclone {args[0]} failed (exit {result.returncode})\n"
            f"{result.stderr.strip()}"
        )
    return result


def password_env_var(remote: str) -> str:
    """rclone's per-remote override variable for the password option."""
    return f"RCLONE_CONFIG_{re.sub(r'[^A-Za-z0-9]', '_', remote).upper()}_PASS"


def use_password_from_env(remote: str) -> None:
    """Hand NEXTCLOUD_APP_PASSWORD from .env to rclone, obscured.

    rclone only accepts the password in its own obscured form, and a plain one
    in rclone.conf fails with "couldn't decrypt password". Keeping the secret
    only in .env and obscuring it here at startup means rclone.conf needs no
    password at all, and the host does not need rclone installed. A remote
    specific environment variable beats the config file in rclone, so this
    also overrides a stale or plain `pass` line left in rclone.conf.
    """
    password = os.environ.get("NEXTCLOUD_APP_PASSWORD")
    if not password:
        return
    result = subprocess.run(
        [RCLONE, "obscure", "-"],
        input=password,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise NextcloudError(f"rclone obscure failed: {result.stderr.strip()}")
    os.environ[password_env_var(remote)] = result.stdout.strip()


def check_connection(remote: str) -> None:
    """Fail fast at startup rather than three hours into a run."""
    folder = local_folder(remote)
    if folder is not None:
        if not Path(folder).is_dir():
            raise NextcloudError(
                f"The projects folder {folder} does not exist (or the disk it is "
                "on is not connected). Connect it, or run make setup to choose "
                "another folder."
            )
        logger.info("Projects folder on this Mac: %s (no Nextcloud)", folder)
        return
    try:
        _run(["lsd", f"{remote}:", "--max-depth", "1"], timeout=30)
    except NextcloudError as exc:
        raise NextcloudError(
            "Cannot reach Nextcloud. Is this computer on the network (or VPN) the "
            "server needs, and does Nextcloud open in the browser? A changed "
            "app password: make setup. Checks: make doctor.\n"
            f"Original error: {exc}"
        ) from exc
    logger.info("Nextcloud remote %r reachable", remote)


def list_dirs(root: str, depth: int = 2) -> set[str]:
    """Directories under `root`, as paths relative to it, `depth` levels deep.

    Raises NextcloudError if `root` itself does not exist.
    """
    result = _run(
        ["lsjson", "--dirs-only", "--recursive", "--max-depth", str(depth), root],
        timeout=60,
    )
    try:
        entries = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise NextcloudError(f"Could not parse rclone lsjson output: {exc}") from exc
    return {entry["Path"] for entry in entries}


def dir_readable(path: str) -> bool:
    """Can this folder's contents be listed? Read only.

    False when Nextcloud says it does not exist, and also when Nextcloud still
    lists a deleted folder in its parent but cannot open it (seen in the
    pilot: a stale entry for a deleted Processing/).
    """
    cmd = [RCLONE, *COMMON_FLAGS, "lsjson", "--max-depth", "1", path]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise NextcloudError(f"rclone timed out listing {path}") from exc
    if result.returncode == 0:
        return True
    if result.returncode == RCLONE_EXIT_DIR_NOT_FOUND:
        return False
    raise NextcloudError(
        f"rclone lsjson failed (exit {result.returncode}) on {path}\n"
        f"{result.stderr.strip()}"
    )


def make_dir(path: str) -> None:
    """Create a folder (and its parents). Never under Recordings: _run refuses."""
    _run(["mkdir", path], timeout=60)


def _partial_json(stdout: str) -> list:
    """Entries from lsjson output, also when an error cut the list short."""
    text = stdout.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(text.rstrip(",") + "]")
    except json.JSONDecodeError as exc:
        raise NextcloudError(f"Could not parse rclone lsjson output: {exc}") from exc


def find_markers(remote: str, name: str, depth: int) -> list[str]:
    """Folders (relative to the account root) that contain a file `name`.

    Searches `depth` levels deep: projects may sit inside shared or group
    folders. Read only.

    A folder that cannot be listed (deleted but still listed, no permission)
    is reported and skipped; it never stops the search for the others.
    """
    cmd = [
        RCLONE,
        *COMMON_FLAGS,
        "lsjson",
        "--recursive",
        "--files-only",
        "--max-depth",
        str(depth),
        "--include",
        name,
        f"{remote}:",
    ]
    logger.debug("rclone %s", " ".join(cmd[1 + len(COMMON_FLAGS) :]))
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise NextcloudError("rclone timed out searching for project markers") from exc
    if result.returncode != 0:
        unreadable = [
            line.split(" : ", 1)[1].split(": error listing", 1)[0]
            for line in result.stderr.splitlines()
            if " : " in line and "error listing" in line
        ]
        if result.returncode != RCLONE_EXIT_DIR_NOT_FOUND or not unreadable:
            raise NextcloudError(
                f"rclone lsjson failed (exit {result.returncode})\n"
                f"{result.stderr.strip()}"
            )
        for folder in unreadable:
            logger.warning(
                "Project search: cannot open %r (deleted, or no permission); "
                "skipped it and searched the rest",
                folder or "(top level)",
            )
    entries = _partial_json(result.stdout)
    return sorted(
        e["Path"].rsplit("/", 1)[0]
        for e in entries
        if e.get("Name") == name and "/" in e["Path"]
    )


def list_recordings(recordings_path: str) -> list[dict]:
    """Every file under Recordings/, as rclone lsjson entries. Read only.

    Classifying them (audio or not, in a participant folder or not, empty or
    not) is state.classify_recordings(), so that nothing is silently ignored.
    """
    # A temporary server answer is tried again, as for other reads.
    cmd = [RCLONE, *COMMON_FLAGS, "lsjson", "--recursive", "--files-only"]
    result = _read([*cmd, recordings_path], 600, recordings_path)
    if result.returncode != 0:
        raise NextcloudError(
            f"rclone lsjson failed (exit {result.returncode}) on {recordings_path}\n"
            f"{result.stderr.strip()}"
        )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise NextcloudError(f"Could not parse rclone lsjson output: {exc}") from exc


# Temporary answers from Nextcloud: worth a short wait before giving up on a
# read. Pilot: "503 Service Unavailable: Could not open file" on a lock note
# made the run skip that recording.
_TRANSIENT = re.compile(
    r"\b(502|503|504|423)\b|ServiceUnavailable|Bad Gateway|Gateway Timeout|Locked",
    re.IGNORECASE,
)
READ_RETRY_WAITS = (5, 15)  # seconds before the second and third try


def _read(cmd: list[str], timeout: int, what: str) -> subprocess.CompletedProcess:
    """Run a read-only rclone command; on a temporary server error, wait and
    try again (three tries in all). Any other outcome returns at once."""
    for wait in (*READ_RETRY_WAITS, None):
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise NextcloudError(f"rclone timed out reading {what}") from exc
        if (
            result.returncode == 0
            or wait is None
            or not _TRANSIENT.search(result.stderr)
        ):
            return result
        logger.warning(
            "Nextcloud answered with a temporary error reading %s; trying again in %ds",
            what,
            wait,
        )
        time.sleep(wait)
    return result


def read_text(remote_path: str) -> str | None:
    """Contents of a small remote text file, or None if it does not exist."""
    cmd = [RCLONE, *COMMON_FLAGS, "cat", remote_path]
    result = _read(cmd, 60, remote_path)
    if result.returncode == 0:
        return result.stdout
    if result.returncode in (RCLONE_EXIT_DIR_NOT_FOUND, RCLONE_EXIT_FILE_NOT_FOUND):
        return None
    raise NextcloudError(
        f"rclone cat failed (exit {result.returncode}) on {remote_path}\n"
        f"{result.stderr.strip()}"
    )


def write_text(remote_path: str, text: str, timeout: int = 60) -> None:
    """Write a small remote text file (a lock or failure note), replacing it.

    Uploaded from a temporary file with chunking off, as one plain PUT. Not
    `rclone rcat`: a stream of unknown size goes through Nextcloud's chunked
    upload endpoint, which DKFZ's server refused with 403 for lock notes in
    the pilot while plain uploads of small files went through.
    """
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "note"
        local.write_text(text, encoding="utf-8")
        _run(
            ["copyto", "--webdav-nextcloud-chunk-size=0", str(local), remote_path],
            timeout=timeout,
        )


def delete_file(remote_path: str) -> None:
    """Delete one small remote file (a lock or failure note). Never a folder."""
    _run(["deletefile", remote_path], timeout=60)


# -- lock notes ------------------------------------------------------------------
# One lock note for everything a machine takes on (a recording, a translation;
# coding in the run when it comes): write a note with a random token, wait,
# read it back, and go ahead only if the token is still ours.

LOCK_SETTLE_SECONDS = 5  # wait before reading a lock note back


def take_lock(lock_remote: str, now) -> str | None:
    """Our token when the lock note is still ours after the wait, None when
    another machine wrote after us. Raises NextcloudError."""
    from audio_to_insight import state

    token = uuid.uuid4().hex
    write_text(lock_remote, state.lock_note(state.hostname(), token, now))
    time.sleep(LOCK_SETTLE_SECONDS)
    mine = (state.parse_note(read_text(lock_remote)) or {}).get("token")
    return token if mine == token else None


def drop_lock(lock_remote: str, token: str) -> None:
    """Remove our lock note, and only ours. Never raises: a note left behind
    counts as left over once it is LOCK_STALE_HOURS old."""
    from audio_to_insight import state

    try:
        note = state.parse_note(read_text(lock_remote)) or {}
        if note.get("token") == token:
            delete_file(lock_remote)
    except NextcloudError:
        logger.warning(
            "Could not remove the lock note %s; it expires after %d hours",
            lock_remote,
            state.LOCK_STALE_HOURS,
        )


# Transfers get time by size: at least 30 minutes, and enough for the file
# at this slow a rate (a large WAV over a VPN), instead of one fixed limit
# that cut large files off and then retried them twice more.
SLOWEST_RATE = 256 * 1024  # bytes per second


def transfer_timeout(size: int | None) -> int:
    return max(1800, int((size or 0) / SLOWEST_RATE))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=4, max=30))
def download(remote_path: str, local_dir: Path, size: int | None = None) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    _run(
        ["copyto", remote_path, str(local_dir / Path(remote_path).name)],
        timeout=transfer_timeout(size),
    )
    local = local_dir / Path(remote_path).name

    if not local.exists() or local.stat().st_size == 0:
        raise NextcloudError(
            f"Downloaded {remote_path} but the local file is missing or empty. "
            "Refusing to transcribe silence."
        )
    logger.info("Downloaded %s (%.1f MB)", remote_path, local.stat().st_size / 1e6)
    return local


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=4, max=30))
def upload_file(local: Path, remote_path: str, *, overwrite: bool) -> None:
    """Upload one file. copyto, never sync: it cannot delete anything.

    `overwrite` is required so every caller states its intent. With
    overwrite=False an existing file is left as it is (--ignore-existing).
    Whether a Working_On file may be replaced is decided by the caller, from
    state.working_on_plan(), before this is called.
    """
    args = ["copyto", str(local), remote_path]
    if not overwrite:
        args.insert(1, "--ignore-existing")
    size = local.stat().st_size if local.is_file() else None
    _run(args, timeout=transfer_timeout(size))
    logger.debug("Uploaded %s", remote_path)


def copy_on_server(src: str, dst: str, size: int | None = None) -> None:
    """Copy one file from one remote path to another, without the laptop.

    Owner's decision (2026-10-16): the audio copy in Working_On is copied
    from Recordings on the server instead of being uploaded again. Only
    copyto: the source is read, never moved, renamed or deleted, and the
    guard in _run() checks the destination as for any write.
    --ignore-existing: an audio copy already in Working_On is left as it is.
    """
    _run(["copyto", "--ignore-existing", src, dst], timeout=transfer_timeout(size))
    logger.debug("Copied %s to %s", src, dst)


def upload_dir(
    local_dir: Path, remote_dir: str, exclude: list[str] | None = None
) -> int:
    """Upload a directory's contents with `copy`, replacing same-named files.

    Used only for AI_Backup, which holds machine output nobody edits: when a
    recording is transcribed again (no completion marker), its new output
    replaces the old. `copy` never deletes at the destination; `sync` would,
    and must never be used.

    Exclusions ignore case: recorders write `.WAV` as often as `.wav`, and a
    case-sensitive `*.wav` once let every `.WAV` recording into AI_Backup.
    """
    args = ["copy", str(local_dir), remote_dir]
    if exclude:
        args.append("--ignore-case")
    for pattern in exclude or []:
        args += ["--exclude", pattern]
    total = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file())
    _run(args, timeout=transfer_timeout(total))
    patterns = [p.lower() for p in exclude or []]
    count = sum(
        1
        for f in local_dir.rglob("*")
        if f.is_file() and not any(fnmatch.fnmatch(f.name.lower(), p) for p in patterns)
    )
    logger.info("Uploaded %d file(s) to %s", count, remote_dir)
    return count


# rclone's documented exit codes for "directory not found" / "file not found".
RCLONE_EXIT_DIR_NOT_FOUND = 3
HASH_TYPES = ["--hash-type", "SHA-1", "--hash-type", "MD5"]
RCLONE_EXIT_FILE_NOT_FOUND = 4


def list_files(remote_dir: str) -> dict[str, dict] | None:
    """Entries directly inside a remote folder, by name, or None if it is absent.

    Each entry is rclone's lsjson record (Size, IsDir, Hashes, ...). Hashes
    are requested so a file can be compared with another without download.
    Any failure other than "not found" raises: when unsure what is there, the
    caller must not go ahead and risk writing over it.
    """
    # Only the hashes compared (state.same_file): in a local folder rclone
    # would otherwise compute nine kinds for every file, audio copies included.
    cmd = [RCLONE, *COMMON_FLAGS, "lsjson", "--hash", *HASH_TYPES, remote_dir]
    result = _read(cmd, 120, remote_dir)
    if result.returncode == RCLONE_EXIT_DIR_NOT_FOUND:
        return None
    if result.returncode != 0:
        raise NextcloudError(
            f"rclone lsjson failed (exit {result.returncode}) on {remote_dir}\n"
            f"{result.stderr.strip()}"
        )
    try:
        return {entry["Name"]: entry for entry in json.loads(result.stdout)}
    except (json.JSONDecodeError, KeyError) as exc:
        raise NextcloudError(f"Could not parse rclone lsjson output: {exc}") from exc


def remote_size(remote_path: str) -> int | None:
    """The size of one remote file in bytes, or None if there is none. Any
    other failure raises: unsure what is there, the caller must not write."""
    cmd = [RCLONE, *COMMON_FLAGS, "lsjson", "--stat", remote_path]
    result = _read(cmd, 60, remote_path)
    if result.returncode in (RCLONE_EXIT_DIR_NOT_FOUND, RCLONE_EXIT_FILE_NOT_FOUND):
        return None
    if result.returncode != 0:
        raise NextcloudError(
            f"rclone lsjson failed (exit {result.returncode}) on {remote_path}\n"
            f"{result.stderr.strip()}"
        )
    try:
        entry = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise NextcloudError(f"Could not parse rclone lsjson output: {exc}") from exc
    if entry.get("IsDir"):
        raise NextcloudError(f"{remote_path} is a folder, not a file")
    return int(entry.get("Size", -1))


def exists(remote_path: str) -> bool:
    try:
        _run(["lsjson", remote_path, "--stat"], timeout=60)
        return True
    except NextcloudError:
        return False

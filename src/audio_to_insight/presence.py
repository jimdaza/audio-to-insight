"""What this machine leaves in each project's Processing/ besides the run
report (owner, 2026-11-01):

- `_records/<host>/`: a copy of this project's rows of the thesis records
  (bench.jsonl, translation.jsonl, coding.jsonl; numbers and file names,
  never text), rewritten only when a row was added. The records were on
  one machine's disk alone; a lost Mac lost the timing data.
- `_machines/<host>.txt`: when this machine last ran for the project and
  how it went. Written once a day, or when the outcome changes, so it
  stays fresh without a Nextcloud notification every hour. The run report
  of any machine names another that has been silent for STALE_HOURS: an
  unattended VM that stopped no longer goes unnoticed.

Neither ever fails a run (a ReadOnlyViolation aside: always a bug), and
neither is written in a dry run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone

from audio_to_insight import nextcloud, state
from audio_to_insight.config import Config, Project, state_path

logger = logging.getLogger(__name__)

RECORDS = "_records"
MACHINES = "_machines"
STALE_HOURS = 48
MEMORY = "presence.json"  # in state/: what was last written, per project


def host() -> str:
    """This machine's name, safe as a file name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", state.hostname()) or "machine"


def _memory() -> dict:
    try:
        return json.loads((state_path() / MEMORY).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _remember(memory: dict) -> None:
    try:
        path = state_path() / MEMORY
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(memory, indent=1, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        logger.debug("could not remember %s: %s", MEMORY, exc)


def _rows(path, project: str) -> str:
    """The lines of a record that belong to the project, as they are."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    kept = []
    for line in lines:
        try:
            if json.loads(line).get("project") == project:
                kept.append(line)
        except (ValueError, AttributeError):
            continue
    return "\n".join(kept) + "\n" if kept else ""


def backup(config: Config, project: Project) -> None:
    """This project's rows of every record, to Processing/_records/<host>/,
    when they changed."""
    from analysis.coding import LOG_NAME as CODING
    from audio_to_insight.translate import LOG_NAME as TRANSLATION

    memory = _memory()
    sent = memory.setdefault("backup", {})
    for path in (
        config.bench_path,
        state_path() / TRANSLATION,
        state_path() / CODING,
    ):
        text = _rows(path, project.name)
        if not text:
            continue
        key = f"{project.name}|{path.name}"
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if sent.get(key) == digest:
            continue
        remote = project.path("processing", RECORDS, host(), path.name)
        try:
            nextcloud.write_text(remote, text, timeout=600)
        except nextcloud.ReadOnlyViolation:
            raise
        except nextcloud.NextcloudError as exc:
            logger.warning(
                "%s: records not copied (next run tries): %s", project.name, exc
            )
            continue
        sent[key] = digest
        logger.info(
            "%s: records copied to Processing/%s/%s/", project.name, RECORDS, host()
        )
    _remember(memory)


def heartbeat(project: Project, status: str, summary: str, now: datetime) -> None:
    """Processing/_machines/<host>.txt: once a day, or when `status` ("ok",
    "needs attention", "failed") changes."""
    memory = _memory()
    beats = memory.setdefault("heartbeat", {})
    last = beats.get(project.name, {})
    day = now.date().isoformat()
    last_ok = (
        now.isoformat(timespec="minutes") if status == "ok" else last.get("last_ok")
    )
    if last.get("day") == day and last.get("status") == status:
        return
    text = (
        f"audio-to-insight on {host()}\n"
        f"Last run: {now:%Y-%m-%d %H:%M} UTC: {status}"
        + (f" ({summary})" if summary else "")
        + "\n"
        + f"Last run without a problem: {last_ok or 'none yet'}\n"
        + "\nWritten once a day by this machine's runs. A run report says when a\n"
        "machine has been silent for two days; delete this file when the\n"
        "machine no longer runs the pipeline.\n"
    )
    try:
        nextcloud.write_text(
            project.path("processing", MACHINES, f"{host()}.txt"), text
        )
    except nextcloud.ReadOnlyViolation:
        raise
    except nextcloud.NextcloudError as exc:
        logger.warning("%s: could not write this machine's note: %s", project.name, exc)
        return
    beats[project.name] = {"day": day, "status": status, "last_ok": last_ok}
    _remember(memory)


def silent(project: Project, now: datetime) -> list[str]:
    """Other machines whose note in Processing/_machines is older than
    STALE_HOURS, by the file's own modification time (no download)."""
    folder = project.path("processing", MACHINES)
    try:
        if not nextcloud.dir_readable(folder):
            return []
        entries = nextcloud.list_recordings(folder)
    except nextcloud.NextcloudError:
        return []
    found = []
    for entry in entries:
        name = str(entry.get("Path", ""))
        if not name.endswith(".txt") or "/" in name or name == f"{host()}.txt":
            continue
        try:
            when = datetime.fromisoformat(str(entry["ModTime"]).replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if now - when > timedelta(hours=STALE_HOURS):
            found.append(
                f"{name[:-4]}: no run since {when.astimezone(timezone.utc):%Y-%m-%d %H:%M} "
                f"UTC (delete Processing/{MACHINES}/{name} if it is retired)"
            )
    return sorted(found)

"""One way to take on a piece of work in a project (a translation; a coding):
the same notes, the same safety, as for a recording.

    Processing/<folder>/<name>.lock          while a machine works on it
    Processing/<folder>/<name>.failed.json   after a failed try
    staging/<folder>/<prefix>-*/             the work files, removed after

A lock note another machine holds (and that is not left over) is left
alone; a claim that loses the race goes away quietly (nextcloud.take_lock).
After state.MAX_ATTEMPTS failures the item waits for a person. A success
removes an old failure note. Interview text never stays on the machine: the
work folder goes in any case, and a run killed before that is swept by
housekeeping after 24 hours, as a recording's files are.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from audio_to_insight import nextcloud, state

logger = logging.getLogger(__name__)

DONE, FAILED, ATTENTION, BUSY = "done", "failed", "attention", "busy"


@dataclass
class Result:
    status: str  # DONE, FAILED, ATTENTION or BUSY
    why: str | None = None  # the error (FAILED, ATTENTION)


# Not read yet: the step lists the folders itself (a step run on its own).
UNREAD = object()


@dataclass
class ReviewFolders:
    """Working_On and Translated, listed once per project and run, for the
    translation step, the coding step and the run report (owner,
    2026-11-01: they listed them three times). The run adds each
    translation it uploads (`translated`), so coding and the report see it."""

    working: list[dict]  # rclone lsjson entries (Path, Size, ...)
    translated: list[str]  # paths in Translated/

    @property
    def working_paths(self) -> list[str]:
        return [e["Path"] for e in self.working]

    @classmethod
    def read(cls, project) -> ReviewFolders | None:
        """None while Translated/ does not exist yet (a dry run before the
        first real run). Raises nextcloud.NextcloudError."""
        if not nextcloud.dir_readable(project.path("translated")):
            return None
        return cls(
            nextcloud.list_recordings(project.path("working_on")),
            [e["Path"] for e in nextcloud.list_recordings(project.path("translated"))],
        )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def run(
    config,
    project,
    folder: str,
    name: str,
    what: str,
    work: Callable[[Path], str | None],
) -> Result:
    """Take on `name` in `project` and run `work(folder)`, which returns why
    it failed, or None. `what` names the item in the log (no text of it)."""
    lock_remote = project.path("processing", folder, f"{name}.lock")
    failed_remote = project.path("processing", folder, f"{name}.failed.json")
    try:
        failure = state.parse_note(nextcloud.read_text(failed_remote))
        if state.needs_attention(failure):
            return Result(ATTENTION, str(failure.get("last_error", "?")))
        lock = state.parse_note(nextcloud.read_text(lock_remote))
        if lock is not None and not state.lock_is_stale(lock, _now()):
            logger.info(
                "%s: %s is being worked on by %s",
                project.name,
                what,
                lock.get("host", "?"),
            )
            return Result(BUSY)
        token = nextcloud.take_lock(lock_remote, _now())
        if token is None:
            logger.info("%s: %s taken by another machine", project.name, what)
            return Result(BUSY)
    except nextcloud.NextcloudError as exc:
        logger.warning("%s: %s: no lock note: %s", project.name, what, exc)
        return Result(BUSY)

    base = config.staging_dir / folder
    base.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"{folder.strip('_')}-", dir=base))
    try:
        error = work(scratch)
        if error is None:
            if failure is not None:
                try:
                    nextcloud.delete_file(failed_remote)
                except nextcloud.NextcloudError:
                    logger.warning(
                        "Could not remove the old failure note %s", failed_remote
                    )
            return Result(DONE)
        try:
            nextcloud.write_text(
                failed_remote,
                state.failure_note(failure, state.hostname(), error, _now()),
            )
        except nextcloud.NextcloudError as exc:
            logger.warning(
                "Could not write the failure note %s: %s", failed_remote, exc
            )
        return Result(FAILED, error)
    finally:
        # Interview text never stays on the machine (CLAUDE.md).
        shutil.rmtree(scratch, ignore_errors=True)
        nextcloud.drop_lock(lock_remote, token)

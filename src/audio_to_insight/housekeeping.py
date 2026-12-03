"""Local housekeeping: what this machine keeps, and getting rid of it.

The pipeline keeps no audio and no transcript text on the machine once a
recording is safely in Nextcloud. Three things can still linger, and this
module deals with each:

  1. Leftovers of a run that was killed outright (power off, out of memory).
     The normal cleanup never ran, so a local copy of a recording, and its
     transcript, may sit in staging. clean_staging() removes them at the start
     of the next run.

  2. Logs. They hold file names, participant IDs and error messages, never
     content. The log file is size-capped (see LOG_MAX_BYTES).

  3. Metadata about a project after it has ended and been unshared:
     completion sentinels (IDs, file names, model, timings), log lines, and
     benchmark rows. forget_project() removes them, keeping the benchmark rows
     unless asked otherwise, because those are thesis data.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from pathlib import Path

from audio_to_insight import state

logger = logging.getLogger(__name__)

# A staging folder untouched for this long is a crash leftover. Generous, so a
# transcription still running on this machine is never cleaned under its feet.
STALE_HOURS = state.LOCK_STALE_HOURS

LOG_MAX_BYTES = 5 * 1024 * 1024  # per log file
LOG_BACKUPS = 3  # pipeline.log.1 .. .3; older ones are deleted


def _newest_mtime(folder: Path) -> float:
    times = [folder.stat().st_mtime]
    times += [p.stat().st_mtime for p in folder.rglob("*")]
    return max(times)


def clean_staging(
    staging_dir: Path, now: float | None = None, dry_run: bool = False
) -> list[Path]:
    """Remove crash leftovers from staging. Returns what was (or would be) removed.

    Layout: staging/<project>/<participant>/<recording>/. In each recording
    folder only the completion sentinel may stay; anything else in a folder
    untouched for STALE_HOURS is a leftover (a downloaded recording, partial
    transcript files). Exception: a finished transcript waiting to upload
    (state.pending_upload) is kept whole. Recent folders are left alone: another run on this
    machine may be working in them.
    """
    now = time.time() if now is None else now
    removed: list[Path] = []
    if not staging_dir.exists():
        return removed
    for recording in sorted(staging_dir.glob("*/*/*")):
        if not recording.is_dir():
            continue
        if now - _newest_mtime(recording) < STALE_HOURS * 3600:
            continue
        if state.pending_upload(recording):
            # A finished transcript Nextcloud refused: the outbox. Kept until
            # a run uploads it; every run reports it as waiting.
            continue
        for path in sorted(recording.iterdir()):
            if path.name == state.SENTINEL_NAME and state.is_complete(recording):
                continue
            removed.append(path)
            if not dry_run:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
        if not dry_run and not any(recording.iterdir()):
            recording.rmdir()
    if removed:
        logger.warning(
            "%s %d leftover file(s) from an interrupted run: %s",
            "Would remove" if dry_run else "Removed",
            len(removed),
            ", ".join(str(p.relative_to(staging_dir)) for p in removed[:10]),
        )
    return removed


def _rewrite_without(path: Path, drop) -> int:
    """Rewrite a text file without the lines `drop` matches. Returns how many
    lines were dropped. Atomic: a crash leaves the old file, never half."""
    if not path.exists():
        return 0
    kept, dropped = [], 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if drop(line):
                dropped += 1
            else:
                kept.append(line)
    if dropped:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(kept), encoding="utf-8")
        os.replace(tmp, path)
    return dropped


def forget_project(
    name: str,
    slug: str,
    staging_dir: Path,
    log_dir: Path,
    bench_path: Path,
    drop_bench: bool = False,
    confirm: bool = False,
) -> dict[str, int]:
    """Remove what this machine still knows about one project.

    Unshare the project in Nextcloud first; otherwise the next run finds it
    again and starts new records. Without `confirm`, nothing is changed and
    the counts say what would be removed.

    Removes: the project's staging folder (sentinels and any leftovers), and
    every log line that names the project or its folder slug. Benchmark rows
    are kept unless `drop_bench`: they are thesis data and hold no content.
    """
    project_dir = staging_dir / slug
    files = (
        [p for p in project_dir.rglob("*") if p.is_file()]
        if project_dir.exists()
        else []
    )

    # The name as a whole: forgetting "Study" leaves the lines of
    # "Study 2" and "Pilot Study" alone.
    mentions = re.compile(
        r"(?<!\w)(?<!\w )(?:"
        + re.escape(name)
        + "|"
        + re.escape(slug)
        + r")(?!\w)(?! \w)"
    )
    log_files = sorted(log_dir.glob("pipeline.log*")) if log_dir.exists() else []

    def bench_row_of_project(line: str) -> bool:
        try:
            return json.loads(line).get("project") == name
        except json.JSONDecodeError:
            return False

    report = {"staging_files": len(files), "log_lines": 0, "bench_rows": 0}
    if not confirm:
        for log in log_files:
            with log.open("r", encoding="utf-8", errors="replace") as handle:
                report["log_lines"] += sum(
                    1 for line in handle if mentions.search(line)
                )
        if bench_path.exists():
            with bench_path.open("r", encoding="utf-8") as handle:
                report["bench_rows"] = sum(
                    1 for line in handle if bench_row_of_project(line)
                )
        return report

    shutil.rmtree(project_dir, ignore_errors=True)
    for log in log_files:
        report["log_lines"] += _rewrite_without(log, mentions.search)
    if bench_path.exists():
        if drop_bench:
            report["bench_rows"] = _rewrite_without(bench_path, bench_row_of_project)
        else:
            with bench_path.open("r", encoding="utf-8") as handle:
                report["bench_rows"] = sum(
                    1 for line in handle if bench_row_of_project(line)
                )
    return report

"""Orchestration.

Order matters at three points, and each one is a bug that was fixed rather
than a preference:

  1. The skip check consults the completion marker (here and in AI_Backup),
     never folder contents.
     The original shell script treated a non-empty backup folder as finished,
     so a run that died mid-copy caused that recording to be skipped forever.

  2. The sentinel is marked uploaded=True only after every upload succeeded,
     and is then uploaded to AI_Backup last. A crash before that leaves no
     marker, so the next run transcribes the recording again.

  3. Recordings are never moved or written (nextcloud refuses it). A machine
     announces its work with a lock note in Processing/, removed afterwards; a
     failure leaves a .failed.json note there instead, so problems are visible
     in Nextcloud and reported at the end of every run.
"""

from __future__ import annotations

import fcntl
import logging
import logging.handlers
import os
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audio_to_insight import (
    bench,
    coding_step,
    docx_export,
    engines,
    housekeeping,
    jobs,
    language_id,
    layout,
    nextcloud,
    notify,
    presence,
    report,
    state,
    transcribe,
    translate_step,
    whisperx_runner,
)
from audio_to_insight.config import (
    Config,
    ConfigError,
    Project,
    make_project,
    parse_marker,
)

logger = logging.getLogger(__name__)


# Outcomes of process_one(), counted in the end-of-run report.
DONE_NOW = "transcribed"
ALREADY_DONE = "already done"
WOULD_PROCESS = "waiting (would be transcribed)"
IN_PROGRESS = "in progress on another machine"
FAILED = "failed this run"
NEEDS_ATTENTION = "needs attention (failed repeatedly)"
UNREADABLE = "could not check its folders"
LOCK_FAILED = "could not write its lock note in Processing"
WAITING_UPLOAD = "transcribed, waiting on this machine to upload"
WOULD_UPLOAD = "transcribed here, would upload"
LOCAL_CLASH = "its folder on this machine holds another recording's transcript"
NO_DISK = "waiting: not enough free disk space on this machine"
NOT_DONE = (
    LOCAL_CLASH,
    NO_DISK,
    WOULD_PROCESS,
    WAITING_UPLOAD,
    WOULD_UPLOAD,
    IN_PROGRESS,
    FAILED,
    NEEDS_ATTENTION,
    UNREADABLE,
    LOCK_FAILED,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _setup_file_logging(config: Config) -> logging.Handler:
    # Size-capped: logs hold file names and IDs (never content), and must not
    # grow for ever. See housekeeping.py.
    handler = logging.handlers.RotatingFileHandler(
        config.log_path,
        maxBytes=housekeeping.LOG_MAX_BYTES,
        backupCount=housekeeping.LOG_BACKUPS,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(handler)
    return handler


def local_output_dir(config: Config, project: Project, remote: nextcloud.RemoteFile):
    """Where a recording's outputs and completion sentinel live locally.

    Keyed by project as well as participant and file name. Without the project
    level, ID1/REC001.m4a in a second project would find the first project's
    sentinel and be skipped as already done, silently.
    """
    return config.staging_dir / project.slug / remote.participant_id / remote.stem


# Saved stages of an unfinished transcription; see whisperx_runner.
CHECKPOINTS = (whisperx_runner.ASR_CHECKPOINT, whisperx_runner.ALIGN_CHECKPOINT)


def _clear_local(
    local_out, keep_sentinel: bool, keep_checkpoints: bool = False
) -> None:
    """Remove a recording's local files, optionally keeping its sentinel, or
    the saved transcription for the next attempt (removed by clean_staging if
    nobody comes back for it within a day)."""
    keep = set()
    if keep_sentinel and state.sentinel_path(local_out).exists():
        keep.add(state.SENTINEL_NAME)
    if keep_checkpoints:
        keep.update(CHECKPOINTS)
    if not local_out.exists():
        return
    if not keep or not any((local_out / name).exists() for name in keep):
        shutil.rmtree(local_out, ignore_errors=True)
        return
    for path in local_out.iterdir():
        if path.name in keep:
            continue
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _inspect(backup_remote: str, working_remote: str):
    """Read both remote folders once. Raises NextcloudError if either fails."""
    return nextcloud.list_files(backup_remote), nextcloud.list_files(working_remote)


# Free disk space a recording needs before it starts: its copy, the 16 kHz
# WAV, the checkpoints and outputs (a few times its size), and room for a
# model downloaded on first use (an alignment model is up to 1.3 GB).
DISK_FLOOR = 5 * 1024**3
DISK_FACTOR = 4


def disk_shortfall(config: Config, size: int | None) -> str | None:
    """None when there is room for a recording of `size` bytes, else what
    is missing, in words for the log and the report."""
    import shutil

    staging = Path(config.staging_dir)
    where = staging if staging.exists() else staging.parent
    try:
        free = shutil.disk_usage(where).free
    except OSError:
        return None  # cannot tell: go on, as before
    need = max(DISK_FLOOR, DISK_FACTOR * int(size or 0))
    if free >= need:
        return None
    return (
        f"{free / 1024**3:.1f} GB free at {where}, {need / 1024**3:.1f} GB needed; "
        "free some space (empty the Trash, delete large files you no longer need)"
    )


def process_one(
    config: Config,
    project: Project,
    remote: nextcloud.RemoteFile,
    dry_run: bool = False,
) -> str:
    """Process a single recording. Returns one of the outcome constants.

    The recording itself is only ever read (downloaded to a local copy).
    """
    stem = remote.stem
    local_out = local_output_dir(config, project, remote)
    source_file = f"{remote.participant_id}/{remote.name}"

    backup_remote = project.path("ai_backup", remote.participant_id, stem)
    working_remote = project.path("working_on", remote.participant_id, stem)
    lock_remote = project.path(
        "processing", remote.participant_id, f"{remote.name}.lock"
    )
    failed_remote = project.path(
        "processing", remote.participant_id, f"{remote.name}.failed.json"
    )

    # Transcribed on an earlier run, but Nextcloud refused the upload.
    pending = state.pending_upload(local_out)
    if pending and (
        pending.get("source_file") != source_file
        or pending.get("project", project.name) != project.name
    ):
        # Another recording's transcript waits in this folder (two names
        # that map to one folder). It is that recording's to upload; using it
        # here would file the wrong transcript under this one.
        logger.error(
            "%s: %s: the folder %s holds the transcript of %s (%s), waiting "
            "to upload; left alone, and this recording is skipped this run",
            project.name,
            source_file,
            local_out,
            pending.get("source_file", "?"),
            pending.get("project", "?"),
        )
        return LOCAL_CLASH

    docx_name = f"{stem}_transcript.docx"
    try:
        # AI_Backup only: its marker decides. Working_On is listed only when
        # it is needed (a dry run's plan; the upload lists both afresh), so a
        # finished recording costs one listing, and a projects folder on the
        # Mac does not hash every audio copy in Working_On on every run.
        backup = nextcloud.list_files(backup_remote)
    except nextcloud.NextcloudError as exc:
        # Unsure what is there, so do nothing with this file.
        logger.error(
            "%s: could not read its Nextcloud folders, skipping %s this run: %s",
            project.name,
            source_file,
            exc,
        )
        return WAITING_UPLOAD if pending else UNREADABLE

    prefix = "[dry-run] " if dry_run else ""
    names = set(backup or {})
    # A forced engine (make run ENGINE=omni) counts only its own family's
    # marker, so a recording is transcribed once per engine; without one,
    # any marker means done.
    forced_family = engines.FORCED_FAMILY.get(config.transcription.force_engine)
    if pending and state.decide(names, pending.get("family") or "w") == state.DONE:
        # Another machine finished it meanwhile with the same engine family;
        # this machine's copy is not needed.
        logger.info(
            "%s%s: %s: finished on another machine meanwhile; the copy waiting "
            "here is not needed",
            prefix,
            project.name,
            source_file,
        )
        if not dry_run:
            _clear_local(local_out, keep_sentinel=False)
        pending = None
    if not pending and state.decide(names, forced_family) == state.DONE:
        logger.info(
            "%s%s: %s already done%s, skipping",
            prefix,
            project.name,
            source_file,
            f" by {config.transcription.force_engine}" if forced_family else "",
        )
        return ALREADY_DONE

    try:
        failure = state.parse_note(nextcloud.read_text(failed_remote))
        lock = state.parse_note(nextcloud.read_text(lock_remote))
    except nextcloud.NextcloudError as exc:
        logger.error(
            "%s: could not read the Processing notes for %s, skipping: %s",
            project.name,
            source_file,
            exc,
        )
        return WAITING_UPLOAD if pending else UNREADABLE
    if state.needs_attention(failure) and not pending:
        logger.warning(
            "%s%s: %s NEEDS ATTENTION: failed %s times, last error: %s. Fix the "
            "cause, then delete %s to try again.",
            prefix,
            project.name,
            source_file,
            failure.get("attempts"),
            str(failure.get("last_error", "?"))[:300],
            failed_remote,
        )
        return NEEDS_ATTENTION
    if lock is not None and lock.get("host") != state.hostname():
        if not lock.get("since"):
            # Unreadable: counted as fresh (unsure means do not take over),
            # but it never ages, so a person has to look.
            logger.warning(
                "%s%s: %s: its lock note %s cannot be read, so it counts as "
                "in progress. If no machine is working on it, delete that note.",
                prefix,
                project.name,
                source_file,
                lock_remote,
            )
            return IN_PROGRESS
        if not state.lock_is_stale(lock, _now()):
            logger.info(
                "%s%s: %s in progress on %s since %s",
                prefix,
                project.name,
                source_file,
                lock.get("host", "?"),
                lock.get("since", "?"),
            )
            return IN_PROGRESS
        logger.warning(
            "%s%s: lock note for %s from %s (since %s) is older than %d hours; "
            "treating it as left over from a crash",
            prefix,
            project.name,
            source_file,
            lock.get("host", "?"),
            lock.get("since", "?"),
            state.LOCK_STALE_HOURS,
        )

    if dry_run:
        if pending:
            logger.info(
                "[dry-run] %s: %s was transcribed on this machine (%s) and is "
                "waiting to upload; a run would upload it without transcribing "
                "again.",
                project.name,
                source_file,
                pending.get("completed_at", "?"),
            )
            return WOULD_UPLOAD
        try:
            working_on = nextcloud.list_files(working_remote)
        except nextcloud.NextcloudError as exc:
            logger.error(
                "[dry-run] %s: could not read the Working_On folder of %s: %s",
                project.name,
                source_file,
                exc,
            )
            return UNREADABLE
        # Which family will run is known only after language ID; a forced
        # run knows it already.
        families = [forced_family] if forced_family else list(state.FAMILIES)
        plan, reason = state.working_on_plan(
            working_on,
            backup,
            docx_name,
            remote.path.rsplit("/", 1)[-1],
            set().union(*(state.machine_docx_names(docx_name, f) for f in families)),
        )
        logger.info(
            "[dry-run] %s: would transcribe %s%s. AI_Backup: %s. Working_On: %s (%s).",
            project.name,
            source_file,
            f" with {config.transcription.force_engine}" if forced_family else "",
            (
                f"{len(backup)} file(s) there; this engine's are replaced, "
                "another engine's kept"
                if backup
                else "new"
            ),
            {
                state.WO_FRESH: "would upload DOCX and audio",
                state.WO_REPLACE: "would replace the untouched DOCX",
                state.WO_LEAVE: "left exactly as it is",
            }[plan],
            reason,
        )
        if failure:
            logger.info(
                "[dry-run] %s: %s has failed %s time(s) before: %s",
                project.name,
                source_file,
                failure.get("attempts"),
                str(failure.get("last_error", "?"))[:300],
            )
        return WOULD_PROCESS

    # -- 0. room on this machine's disk ------------------------------------------
    # Checked before the lock note (owner, 2026-11-01): a full disk part way
    # through fails the recording; this waits for the next run instead,
    # blaming nothing (not a failed attempt).
    if not pending:
        short = disk_shortfall(config, remote.size)
        if short:
            logger.warning("%s: %s waits: %s", project.name, source_file, short)
            return NO_DISK

    # -- 1. announce: "working on it" note --------------------------------------
    try:
        token = nextcloud.take_lock(lock_remote, _now())
    except nextcloud.NextcloudError as exc:
        logger.error(
            "%s: could not write a lock note for %s: %s", project.name, source_file, exc
        )
        return WAITING_UPLOAD if pending else LOCK_FAILED
    if token is None:
        logger.info(
            "%s: %s was taken by another machine just now", project.name, source_file
        )
        return IN_PROGRESS

    try:
        if pending:
            logger.info(
                "%s: %s: uploading the transcript made on %s, no new transcription",
                project.name,
                source_file,
                pending.get("completed_at", "?"),
            )
            local_audio = local_out / pending["audio_file"]
        else:
            local_audio = _transcribe(
                config,
                project,
                remote,
                local_out,
                source_file,
                failure,
                failed_remote,
                done_families={state.family_of_marker(n) for n in names} - {None},
            )
            if local_audio is None:
                return FAILED

        # -- 7. upload --------------------------------------------------------
        # A refusal from Nextcloud must not cost the transcription: whatever
        # goes wrong here, the files stay in the local outbox and the next
        # run uploads them.
        try:
            _upload(
                config,
                project,
                source_file,
                local_out,
                local_audio,
                docx_name,
                backup_remote,
                working_remote,
                recording=remote,
            )
        except Exception as exc:  # noqa: BLE001 - never lose a finished transcript
            logger.warning(
                "%s: %s: transcribed, but the upload failed. Kept on this machine "
                "in %s; the next run uploads it without transcribing again. %s",
                project.name,
                source_file,
                local_out,
                exc,
            )
            return WAITING_UPLOAD

        # -- 9. clear an earlier failure note ----------------------------------
        if failure is not None:
            try:
                nextcloud.delete_file(failed_remote)
            except nextcloud.NextcloudError:
                logger.exception(
                    "Could not remove the old failure note %s", failed_remote
                )

        # Everything is in Nextcloud now. Keep only the sentinel locally, so
        # no participant audio or transcript stays on this machine.
        _clear_local(local_out, keep_sentinel=True)

        logger.info("Done: %s: %s", project.name, source_file)
        return DONE_NOW

    finally:
        nextcloud.drop_lock(lock_remote, token)


def _transcribe(
    config,
    project,
    remote,
    local_out,
    source_file,
    failure,
    failed_remote,
    done_families: set[str] | None = None,
):
    """Download, transcribe and write the DOCX; leave the provisional record
    and the benchmark row. Returns the local audio path, or None on failure
    (failure note written, local files removed)."""
    stem = remote.stem
    tr = config.transcription
    started = time.monotonic()
    result = None
    lid = None
    engine = None
    under_recordings = remote.path.removeprefix(project.path("recordings") + "/")
    try:
        # -- 2. download ------------------------------------------------------
        # A local copy. The recording in Nextcloud is only read.
        local_audio = nextcloud.download(remote.path, local_out, size=remote.size)
        # Decoded once to 16 kHz mono; language ID and every engine read it
        # (deleted before the upload).
        decode_started = time.monotonic()
        pcm = transcribe.pcm_copy(local_audio, local_out)
        decode_seconds = round(time.monotonic() - decode_started, 1)

        # -- 3. language ID and the engine -------------------------------------
        # Detected from the audio, never from a marker. Never fails the
        # recording: if it cannot run, the verdict is UNCERTAIN -> Whisper.
        # A forced Whisper run skips it (owner's decision, 2026-10-16): the
        # verdict would choose nothing, and Whisper detects its own.
        if tr.force_engine == "whisper":
            lid = language_id.not_checked("Whisper forced for this run")
        else:
            lid = language_id.run(local_audio, local_out, pcm=pcm)
        planned = engines.plan(
            lid.language, tr.engines, tr.whisper_engine, tr.force_engine
        )
        engine = engines.choose(
            planned,
            tr.model,
            tr.compute_type,
            tr.whisper_engine,
            tr.whisper_precision,
            tr.omnilingual_model,
            tr.omnilingual_precision,
        )
        _log_route(project, source_file, lid, engine)

        # -- 4. transcribe ----------------------------------------------------
        # A forced engine that fails falls back to Whisper, unless Whisper's
        # output is there already: then its transcription would be thrown
        # away (see the guard below), so it is not made at all.
        forced_family = engines.FORCED_FAMILY.get(tr.force_engine)
        whisper_done = "w" in (done_families or set())
        result = transcribe.run(
            local_audio,
            local_out,
            model=tr.model,
            compute_type=tr.compute_type,
            batch_size=tr.batch_size,
            threads=tr.threads,
            language=tr.language,
            diarize=tr.diarize,
            diarize_device=tr.diarize_device,
            chunk_size=tr.chunk_size,
            min_speakers=tr.min_speakers,
            max_speakers=tr.max_speakers,
            languages_without_alignment=tr.languages_without_alignment,
            engine=engine.name,
            precision=tr.whisper_precision,
            omni_model=tr.omnilingual_model,
            omni_precision=tr.omnilingual_precision,
            # Omnilingual detects no language: it gets language ID's. When it
            # is forced and the two detectors disagreed, Whisper's detection
            # (for the word alignment model); with none at all, it is skipped.
            detected_language=lid.language
            or (lid.whisper.get("language") if tr.force_engine == "omni" else None),
            allow_fallback=not (
                forced_family and forced_family != "w" and whisper_done
            ),
            pcm=pcm,
        )
        if pcm is not None:
            pcm.unlink(missing_ok=True)

        # What actually ran: the chosen engine, or the one that took over
        # after it failed (then the run report says so).
        engine = engines.fell_back(
            engine,
            result.engine,
            result.engine_device,
            result.engine_fallback,
            tr.model,
            tr.whisper_precision,
        )
        if (
            forced_family
            and engines.family(engine.name) != forced_family
            and engines.family(engine.name) in (done_families or set())
        ):
            # A forced test run whose engine could not run: the engine that
            # stepped in has already done this recording, and its files must
            # not be replaced by a forced run. Nothing is uploaded.
            raise transcribe.TranscriptionError(
                f"{tr.force_engine} was forced but could not transcribe "
                f"({engine.fallback}); {engine.name}'s family already has this "
                "recording in AI_Backup, so nothing was written"
            )
        engine.word_timing = "wav2vec2" if result.aligned else "none"
        engine_row = {
            **engine.row(),
            # The GPU engine's process: RSS misses GPU memory, MLX's own
            # counter does not.
            "engine_peak_rss_mb": result.engine_report.get("peak_rss_mb"),
            "gpu_peak_mb": result.engine_report.get("gpu_peak_mb"),
        }
        stage_seconds = dict(result.stage_seconds)
        if lid.checked:
            stage_seconds = {"language_id": lid.seconds, **stage_seconds}
        if pcm is not None:
            # Its own stage since decoding happens once (2026-10-16): earlier
            # rows have it inside language ID and transcription.
            stage_seconds = {"decode": decode_seconds, **stage_seconds}
        # Each engine family's files carry its suffix (owner's decision), so a
        # second engine's output never overwrites the first in AI_Backup.
        family = engines.family(engine.name)

        # -- 5. reviewer DOCX -------------------------------------------------
        docx_export.write(
            result.json_path,
            local_out / state.suffixed(f"{stem}_transcript.docx", family),
            # The reviewer sees it in Working_On under the plain name.
            reviewer_name=f"{stem}_transcript.docx",
            provenance={
                "project": project.name,
                "source_file": source_file,
                "model": engine.model,
                "compute_type": engine.precision,
                "audio_seconds": result.audio_seconds,
                "diarized": result.diarized,
                "aligned": result.aligned,
                "fallback_reason": result.fallback_reason,
                "git_sha": os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"),
                "chunk_size": result.chunk_size,
                "asr_segments": result.asr_segments,
                "cut_off_segments": result.cut_off_segments,
                "engine": engine.label(),
                "language_id": lid.describe(),
            },
        )
        if result.cut_off_segments:
            _CUT_OFF.append(
                (
                    under_recordings,
                    (
                        f"{result.cut_off_segments} of {result.asr_segments or '?'} "
                        f"segments cut off (chunk {result.chunk_size} s)"
                    ),
                )
            )

        # The runner names its files after the downloaded audio
        # (REC001.json), which for a recording in a subfolder is not the
        # recording's name here (session2__REC001).
        _suffix_outputs(local_out, local_audio.stem, family)

        # -- 6. provisional record: the outbox entry --------------------------
        state.mark_complete(
            local_out,
            source_file=source_file,
            outputs=[p.name for p in local_out.iterdir() if p.is_file()],
            model=engine.model,
            compute_type=engine.precision,
            language=result.language,
            duration_seconds=result.audio_seconds,
            wall_seconds=result.wall_seconds,
            diarized=result.diarized,
            uploaded=False,
            extra={
                "project": project.name,
                "audio_file": local_audio.name,
                "family": family,
                "engine": engine_row,
                "language_id": lid.row(),
            },
        )

        # Benchmark: download, transcription and DOCX. Upload time is not part
        # of it, so a refused upload never distorts the thesis timings.
        row = bench.record(
            config.bench_path,
            project=project.name,
            source_file=source_file,
            participant_id=remote.participant_id,
            audio_seconds=result.audio_seconds,
            wall_seconds=round(time.monotonic() - started, 1),
            stage_seconds=stage_seconds,
            model=engine.model,
            compute_type=engine.precision,
            batch_size=tr.batch_size,
            language=result.language,
            diarized=result.diarized,
            aligned=result.aligned,
            n_segments=result.n_segments,
            n_speakers=result.n_speakers,
            fallback_reason=result.fallback_reason,
            reused_stages=result.reused_stages,
            peak_rss_mb=result.peak_rss_mb,
            versions=result.versions,
            diarize_device=result.diarize_device,
            chunk_size=result.chunk_size,
            cut_off_segments=result.cut_off_segments,
            engine=engine_row,
            # Without language ID the row groups apart (bench.setup).
            language_id=lid.row() if lid.checked else None,
        )
        logger.info(
            "Timing: %s: %s: %s", project.name, source_file, bench.timing_line(row)
        )
        # For the run report: only recordings that were transcribed.
        if lid.uncertain:
            _UNCERTAIN.append(
                (under_recordings, f"{lid.describe()}; transcribed with {engine.name}")
            )
        if engine.fallback:
            _FALLBACK.append(
                (under_recordings, f"{engine.name} transcribed: {engine.fallback}")
            )
        return local_audio

    except Exception as exc:  # must record the failure whatever it was
        # The error's text on the first line too, where a person reads first.
        logger.exception("Failed on %s: %s: %s", project.name, source_file, exc)  # noqa: TRY401
        bench.record(
            config.bench_path,
            project=project.name,
            source_file=source_file,
            participant_id=remote.participant_id,
            audio_seconds=result.audio_seconds if result else 0.0,
            wall_seconds=round(time.monotonic() - started, 1),
            stage_seconds=result.stage_seconds if result else {},
            model=engine.model if engine else tr.model,
            compute_type=engine.precision if engine else tr.compute_type,
            batch_size=tr.batch_size,
            language=result.language if result else None,
            diarized=False,
            aligned=False,
            n_segments=0,
            n_speakers=0,
            error=str(exc)[:500],
            engine=engine.row() if engine else None,
            language_id=lid.row() if lid and lid.checked else None,
        )
        try:
            nextcloud.write_text(
                failed_remote,
                state.failure_note(failure, state.hostname(), str(exc), _now()),
            )
        except nextcloud.NextcloudError:
            logger.exception("Could not write the failure note %s", failed_remote)
        # No marker was written, so the next run tries again and its output
        # replaces any partial upload in AI_Backup. A saved transcription is
        # kept, so the retry does not transcribe again.
        _clear_local(local_out, keep_sentinel=False, keep_checkpoints=True)
        return None


# The transcript files whisperx_runner writes for a recording (tsv and vtt are
# deleted), and its stage report: renamed with the family suffix.
OUTPUT_SUFFIXES = ("json", "srt", "txt")


def _suffix_outputs(local_out: Path, stem: str, family: str) -> None:
    """REC001.json -> REC001.w.json and so on, and .stages.json ->
    .stages.w.json: the AI_Backup names of this engine family's output."""
    names = [f"{stem}.{ext}" for ext in OUTPUT_SUFFIXES] + [".stages.json"]
    for name in names:
        path = local_out / name
        if path.is_file():
            path.replace(local_out / state.suffixed(name, family))


def _upload(
    config,
    project,
    source_file,
    local_out,
    local_audio,
    docx_name,
    backup_remote,
    working_remote,
    recording=None,
) -> None:
    """Upload a finished transcript, completion marker last. Raises on any
    refusal; the caller keeps the files for the next run."""
    # Re-read both folders now: a reviewer may have opened the DOCX meanwhile.
    # Working_On is decided BEFORE AI_Backup is replaced, because the
    # "untouched" test compares the Working_On DOCX with the AI_Backup copy of
    # the previous output.
    backup, working_on = _inspect(backup_remote, working_remote)
    # The engine family that made this transcript (the local record says; a
    # record from before families existed is Whisper's, with plain names).
    family = (state.read_sentinel(local_out) or {}).get("family") or "w"
    local_docx = local_out / state.suffixed(docx_name, family)
    if not local_docx.is_file():
        local_docx = local_out / docx_name
    # Reviewers get one transcript per recording (owner's decision): only an
    # untouched copy of this same family's earlier DOCX may be replaced.
    plan, reason = state.working_on_plan(
        working_on,
        backup,
        docx_name,
        local_audio.name,
        state.machine_docx_names(docx_name, family),
    )

    # AI_Backup: machine output only, never the audio. Replaced as a whole
    # when a recording is transcribed again (it had no completion marker).
    nextcloud.upload_dir(
        local_out,
        backup_remote,
        exclude=[f"*.{fmt}" for fmt in config.audio_formats]
        + [state.SENTINEL_NAME, state.SENTINEL_NAME + ".final", "*.tmp"],
    )

    # Working_On: see state.working_on_plan(). Edited, renamed or moved
    # reviewer files are never touched.
    if plan == state.WO_LEAVE:
        logger.warning(
            "%s: %s: Working_On left as it is (%s). The new transcript is in "
            "AI_Backup only: %s",
            project.name,
            source_file,
            reason,
            backup_remote,
        )
    else:
        # Under the plain name: reviewers see ..._transcript.docx, whichever
        # engine made it (the DOCX header says which).
        nextcloud.upload_file(
            local_docx, f"{working_remote}/{docx_name}", overwrite=True
        )
        _audio_to_working_on(
            recording, local_audio, f"{working_remote}/{local_audio.name}"
        )
        logger.info("%s: %s: Working_On %s", project.name, source_file, reason)
    # Which machine DOCX the reviewer works from, for make wer: the marker
    # carries it ("left": the reviewer keeps an earlier one).
    state.update_record(
        local_out,
        working_on_docx=None
        if plan == state.WO_LEAVE
        else {"name": local_docx.name, "sha1": state.sha1_of(local_docx)},
    )

    # -- 8. completion marker ---------------------------------------------------
    # To AI_Backup first, so every machine sees the recording is done; only
    # then does this machine's own record say so.
    final = state.final_record(local_out)
    nextcloud.upload_file(
        final, f"{backup_remote}/{state.marker_name(family)}", overwrite=True
    )
    state.confirm_local(local_out)


# Set when a copy on the server left the wrong size (DKFZ's Nextcloud left
# 0 bytes, 2026-11-02): the rest of the run uploads the audio directly
# instead of making an empty copy first each time. Reset by every run.
_SERVER_COPY = {"works": True}


def _audio_to_working_on(recording, local_audio: Path, dst: str) -> None:
    """The reviewer's audio copy: copied from Recordings on the server
    (owner's decision, 2026-10-16), so a laptop does not upload again what
    the server already has. Only a copy; the recording is never moved or
    deleted. The local copy is uploaded instead when the recording is not
    the size this machine transcribed (replaced meanwhile) or the server
    copy fails.

    Checked by its size afterwards (found on the Mac, 2026-11-02: a copy
    that left an empty file, which "keep what is there" then kept for
    ever). An empty file under the audio's name is never a reviewer's
    work: it is replaced. A file of another size is left as it is, with a
    warning. Still not the right size after the upload: raises, so the
    recording is not marked complete and the next run tries again."""
    size = local_audio.stat().st_size
    there = nextcloud.remote_size(dst)
    if there == size:
        return  # a good copy is already there
    if there:
        logger.warning(
            "The audio copy %s holds %d bytes, not the %d of the recording: "
            "left as it is",
            dst,
            there,
            size,
        )
        return
    replace = there == 0  # an empty file: a copy that failed
    if (
        not replace
        and _SERVER_COPY["works"]
        and recording is not None
        and recording.size == size
    ):
        try:
            nextcloud.copy_on_server(recording.path, dst, size=size)
            got = nextcloud.remote_size(dst)
            if got == size:
                return
            logger.warning(
                "Copying the audio on the server left %s bytes of %d at %s; "
                "uploading it instead, and for the rest of this run",
                got,
                size,
                dst,
            )
            _SERVER_COPY["works"] = False
            replace = got is not None  # our own broken copy
        except nextcloud.ReadOnlyViolation:
            raise
        except nextcloud.NextcloudError as exc:
            logger.warning(
                "Copying the audio on the server failed; uploading it instead: %s",
                str(exc).splitlines()[0] if str(exc) else exc,
            )
    nextcloud.upload_file(local_audio, dst, overwrite=replace)
    got = nextcloud.remote_size(dst)
    if got != size:
        raise nextcloud.NextcloudError(
            f"The audio copy {dst} holds {got} bytes after the upload, not {size}"
        )


def check_layout(project: Project, dry_run: bool = False) -> bool:
    """Is this project's folder there, with the folders the pipeline needs?

    Owner's decision: a project needs only its marker. A real run creates
    every missing folder of the layout (Processing, AI_Backup, Working_On,
    Translated), each with its README; a dry run only says it would. A
    missing Recordings/ is created empty, so a marker dropped into an empty
    folder sets the project up: nothing is ever written inside Recordings/,
    its instructions go into the project's README.txt (only if it has none).
    That run then stops for the project: there is nothing to transcribe yet.
    Returns False, with the reason logged, if the project must be skipped.
    """
    try:
        existing = nextcloud.list_dirs(project.root)
    except nextcloud.NextcloudError as exc:
        logger.error(
            "Project %r: folder not found in Nextcloud, skipping. Check the name "
            "in config.yaml matches the Nextcloud folder exactly.\n%s",
            project.name,
            exc,
        )
        return False

    recordings = project.folders["recordings"]
    if recordings not in existing:
        if dry_run:
            logger.warning(
                "[dry-run] Project %r: no %s folder; a real run will create it "
                "(empty) and every other missing folder. Nothing to transcribe "
                "yet.",
                project.name,
                recordings,
            )
            return False
        if not _create_recordings(project):
            return False
        done = _create_folders(project, _missing_folders(project, existing), existing)
        if done:
            logger.warning(
                "Project %r: set up. Put the interview audio in %s, one folder "
                "per participant study ID (e.g. %s/ID1/REC001.m4a); the next "
                "run transcribes it.",
                project.name,
                recordings,
                recordings,
            )
        return False

    missing = _missing_folders(project, existing)
    # A folder Nextcloud still lists after it was deleted, but cannot open,
    # counts as missing (seen in the pilot with Processing/).
    processing = project.folders["processing"]
    if processing not in missing and not nextcloud.dir_readable(
        project.path("processing")
    ):
        logger.warning(
            "Project %r: %s is listed but cannot be opened (deleted, or a stale "
            "entry in Nextcloud).",
            project.name,
            processing,
        )
        missing.append(processing)
    if not missing:
        return True
    if dry_run:
        logger.warning(
            "[dry-run] Project %r: missing %s; a real run will create it.",
            project.name,
            ", ".join(missing),
        )
        return True
    return _create_folders(project, missing, existing)


def _create_recordings(project: Project) -> bool:
    """Create the project's empty Recordings/ folder, and the project's
    README.txt if it has none. Never writes inside Recordings/."""
    name = project.folders["recordings"]
    path = project.path("recordings")
    try:
        nextcloud.make_dir(path)
        if not nextcloud.dir_readable(path):
            raise nextcloud.NextcloudError("created, but it cannot be opened")
    except nextcloud.NextcloudError as exc:
        logger.error(
            "Project %r: no %s folder, and creating it failed, skipping: %s",
            project.name,
            name,
            exc,
        )
        return False
    logger.info("Project %r: created %s (empty)", project.name, name)
    readme = f"{project.root}/{layout.README_NAME}"
    try:
        if layout.README_NAME not in (nextcloud.list_files(project.root) or {}):
            nextcloud.write_text(readme, layout.root_readme())
    except nextcloud.NextcloudError as exc:
        logger.warning("Project %r: could not write %s: %s", project.name, readme, exc)
    return True


def _missing_folders(project: Project, existing: set[str]) -> list[str]:
    """Folders of the layout this project lacks, parents before children.
    Never Recordings or anything in it."""
    wanted: set[str] = set()
    for role, rel in project.folders.items():
        if role == "recordings":
            continue
        parts = rel.split("/")
        for i in range(1, len(parts) + 1):
            wanted.add("/".join(parts[:i]))
    recordings = project.folders["recordings"]
    return sorted(
        d
        for d in wanted - existing
        if d != recordings and not d.startswith(recordings + "/")
    )


def _create_folders(project: Project, missing: list[str], existing: set) -> bool:
    """Create the missing folders, each with its README. False (project
    skipped) if a folder the pipeline writes to cannot be created or opened;
    a missing human-stage folder (Translated) is only a warning."""
    needed = {project.folders[r] for r in layout.REQUIRED}
    for name in missing:
        path = f"{project.root}/{name}"
        try:
            nextcloud.make_dir(path)
            readable = nextcloud.dir_readable(path)
        except nextcloud.NextcloudError as exc:
            readable = False
            logger.error("Project %r: could not create %s: %s", project.name, name, exc)
        if not readable:
            if name in needed:
                logger.error(
                    "Project %r: %s cannot be opened after creating it, "
                    "skipping. If the folder was deleted, Nextcloud may keep a "
                    "stale entry: in the web interface, create the folder %s in "
                    "%s again (or empty the deleted files bin), then rerun.",
                    project.name,
                    name,
                    name,
                    project.name,
                )
                return False
            logger.warning(
                "Project %r: could not create %s; reviewers need it.",
                project.name,
                name,
            )
            continue
        logger.info("Project %r: created %s", project.name, name)
        readme = layout.READMES.get(name)
        if readme:
            try:
                nextcloud.write_text(f"{path}/{layout.README_NAME}", readme)
            except nextcloud.NextcloudError as exc:
                logger.warning(
                    "Project %r: created %s, but not its %s: %s",
                    project.name,
                    name,
                    layout.README_NAME,
                    exc,
                )
    return True


def run_project(
    config: Config,
    project: Project,
    dry_run: bool = False,
    translate_only: bool = False,
    code_only: bool = False,
) -> int:
    """Process one project: its recordings, then the translations waiting in
    it (translate_step), then the AI coding (coding_step). Returns the number
    of recordings processed."""
    if not check_layout(project, dry_run=dry_run):
        return 0
    if not project.translate_and_code:
        logger.info(
            "%s: transcription only: translation and AI coding are off for this "
            "project (translate_and_code: false in its marker)",
            project.name,
        )
    if translate_only or code_only:
        if project.translate_and_code:
            if translate_only:
                _note(project, translated=_translate(config, project, dry_run))
            else:
                _note(project, coded=_code(config, project, dry_run))
        return 0

    project_recordings = project.path("recordings")
    nextcloud.protect_read_only(project_recordings)
    entries = nextcloud.list_recordings(project_recordings)
    transcribable, issues = state.classify_recordings(entries, config.audio_formats)

    outcomes: Counter[str] = Counter()
    not_done: list[tuple[str, str]] = []
    done_now: list[str] = []
    _CUT_OFF.clear()
    _UNCERTAIN.clear()
    _FALLBACK.clear()
    for entry in transcribable:
        participant, name = state.recording_identity(entry["Path"])
        _SEEN.add((project.name, f"{participant}/{name}"))
        remote = nextcloud.RemoteFile(
            path=f"{project_recordings}/{entry['Path']}",
            name=name,
            size=entry.get("Size", 0),
            participant_id=participant,
        )
        outcome = process_one(config, project, remote, dry_run=dry_run)
        outcomes[outcome] += 1
        if outcome in NOT_DONE:
            not_done.append((entry["Path"], outcome))
        elif outcome == DONE_NOW:
            done_now.append(entry["Path"])

    _report(project, len(transcribable), outcomes, not_done, issues)
    # Working_On and Translated, listed once for translation, coding and
    # the report; each translation uploaded now is added for the next two.
    folders = translated = coded = None
    if project.translate_and_code:
        folders = _review_folders(project)
        translated = _translate(config, project, dry_run, folders)
        if isinstance(folders, jobs.ReviewFolders) and translated is not None:
            folders.translated += [
                translate_step.translated_name(p) for p, _ in translated.translated
            ]
        coded = _code(config, project, dry_run, folders)
    _note(
        project,
        transcribed=outcomes[DONE_NOW],
        attention=sum(1 for _, why in not_done if why == NEEDS_ATTENTION),
        translated=translated,
        coded=coded,
    )
    _write_run_report(
        project,
        len(transcribable),
        done_now,
        not_done,
        issues,
        dry_run=dry_run,
        translated=translated,
        coded=coded,
        folders=folders,
    )
    if not dry_run:
        attention = sum(1 for _, why in not_done if why == NEEDS_ATTENTION)
        _presence(
            config,
            project,
            "needs attention" if attention else "ok",
            f"{outcomes[DONE_NOW]} transcribed"
            + (f", {attention} need(s) a person" if attention else ""),
        )
    return outcomes[DONE_NOW]


def _presence(config: Config, project: Project, status: str, summary: str) -> None:
    """This machine's records copy and its note in Processing (presence.py).
    Never fails the run."""
    try:
        presence.backup(config, project)
        presence.heartbeat(project, status, summary, _now())
    except nextcloud.ReadOnlyViolation:
        raise
    except Exception:  # the run's results are what matter
        logger.exception("%s: could not leave this machine's note", project.name)


# What this run finished, per project, for the Mac notification at its end
# (notify.py: counts and project names only).
_SUMMARY: dict[str, dict[str, int]] = {}


def _note(
    project: Project,
    transcribed: int = 0,
    attention: int = 0,
    translated=None,
    coded=None,
):
    counts = _SUMMARY.setdefault(
        project.name, {"transcribed": 0, "translated": 0, "coded": 0, "attention": 0}
    )
    counts["transcribed"] += transcribed
    counts["attention"] += attention
    for step, done in ((translated, "translated"), (coded, "coded")):
        if step is not None:
            counts[done] += len(getattr(step, done))
            counts["attention"] += len(step.attention)


def _review_folders(project: Project):
    """The run's one listing of Working_On and Translated (jobs.
    ReviewFolders), None before Translated/ exists, or jobs.UNREAD when it
    could not be read (each step then tries, and says so, itself)."""
    try:
        return jobs.ReviewFolders.read(project)
    except nextcloud.ReadOnlyViolation:
        raise
    except nextcloud.NextcloudError as exc:
        logger.warning("%s: Working_On or Translated not listed: %s", project.name, exc)
        return jobs.UNREAD


def _translate(config: Config, project: Project, dry_run: bool, folders=jobs.UNREAD):
    """The translation step after the recordings (translate_step). Its
    problems never stop the run: the next run tries again."""
    try:
        return translate_step.run_project(
            config, project, dry_run=dry_run, folders=folders
        )
    except nextcloud.ReadOnlyViolation:
        raise
    except Exception:  # transcription results must not be lost
        logger.exception("%s: translation step stopped (the error above)", project.name)
        return None


def _code(config: Config, project: Project, dry_run: bool, folders=jobs.UNREAD):
    """The AI coding step after the translations (coding_step). Its
    problems never stop the run: the next run tries again."""
    try:
        return coding_step.run_project(
            config, project, dry_run=dry_run, folders=folders
        )
    except nextcloud.ReadOnlyViolation:
        raise
    except Exception:  # transcription and translation results must not be lost
        logger.exception("%s: coding step stopped (the error above)", project.name)
        return None


def _translation_findings(project: Project, folders=jobs.UNREAD):
    """Read-only translation check, or None when it cannot run. `folders`:
    the run's one listing (jobs.ReviewFolders), else read here."""
    try:
        # Missing Translated/ (a dry run before the first real run creates
        # it): nothing to check yet, and nothing to warn about.
        if folders is jobs.UNREAD:
            folders = jobs.ReviewFolders.read(project)
        if folders is None:
            return None
    except nextcloud.NextcloudError as exc:
        logger.warning("%s: translation check skipped: %s", project.name, exc)
        return None
    paths = folders.working_paths
    return (
        *report.translation_check(paths, list(folders.translated)),
        report.translation_clashes(paths),
    )


# Every recording listed in this run, (project, participant/name): an outbox
# entry for anything else is reported at the end (_orphaned_outbox).
_SEEN: set[tuple[str, str]] = set()

# Recordings transcribed in this project's run whose text Whisper's limit cut
# off: (path under Recordings, what happened). For the run report.
_CUT_OFF: list[tuple[str, str]] = []
# Recordings whose language was UNCERTAIN in this project's run, so they went
# to Whisper: (path under Recordings, what each detector said).
_UNCERTAIN: list[tuple[str, str]] = []
# Recordings the GPU engine could not transcribe in this project's run, so
# WhisperX on the CPU did: (path under Recordings, why).
_FALLBACK: list[tuple[str, str]] = []


def _log_route(project, source_file, lid, engine) -> None:
    """One log line: the language verdict and the engine. Codes only."""
    planned = (
        f"route table: {engine.planned} (not built yet); transcribing with "
        f"{engine.name}"
        if engine.substituted
        else f"transcribing with {engine.name}"
    )
    log = logger.warning if lid.uncertain else logger.info
    log(
        "Language: %s: %s: %s; %s (%.0f s)",
        project.name,
        source_file,
        lid.describe(),
        planned,
        lid.seconds,
    )


def _write_run_report(
    project,
    total,
    done_now,
    not_done,
    issues,
    dry_run=False,
    translated=None,
    coded=None,
    folders=jobs.UNREAD,
):
    """Processing/RUN_REPORT.txt, rewritten only when something changed.
    A failure here never fails the run."""
    # Transcription only: no translation check either (it would list every
    # corrected file as "not translated yet", run after run).
    findings = (
        _translation_findings(project, folders) if project.translate_and_code else None
    )
    clashes: list[str] = []
    if findings:
        missing, misnamed, clashes = findings
        findings = (missing, misnamed)
        for path in clashes:
            logger.warning("  same translation name as another: Working_On/%s", path)
        for path in missing:
            logger.info("  not translated yet: Working_On/%s", path)
        for path in misnamed:
            logger.warning("  translation not named by the rule: Translated/%s", path)
    text = report.build(
        project.name,
        when=_now(),
        host=state.hostname(),
        code=os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"),
        total=total,
        done_now=done_now,
        not_done=not_done,
        issues=issues,
        translation=findings,
        needs_attention=NEEDS_ATTENTION,
        cut_off=list(_CUT_OFF),
        uncertain=list(_UNCERTAIN),
        fallback=list(_FALLBACK),
        clashes=clashes,
        translated=translated,
        coded=coded,
        silent=presence.silent(project, _now()),
        transcription_only=not project.translate_and_code,
    )
    target = project.path("processing", report.REPORT_NAME)
    if dry_run:
        logger.info("[dry-run] %s: the run report would be updated", project.name)
        return
    try:
        if report.changed(text, nextcloud.read_text(target)):
            nextcloud.write_text(target, text)
            logger.info("%s: run report updated: %s", project.name, target)
    except nextcloud.NextcloudError as exc:
        logger.warning("%s: could not update the run report: %s", project.name, exc)


def _report(project, total, outcomes, not_done, issues) -> None:
    """End-of-run summary: nothing untranscribed goes unmentioned."""
    counts = ", ".join(f"{n} {what}" for what, n in sorted(outcomes.items()))
    logger.info(
        "Project %r report: %d recording(s): %s", project.name, total, counts or "none"
    )
    for path, why in not_done:
        logger.info("  not done: Recordings/%s: %s", path, why)
    for path, why in issues:
        logger.warning("  cannot transcribe: Recordings/%s: %s", path, why)


def discover_projects(config: Config) -> list[Project]:
    """Projects for this run: those in config.yaml plus every folder the
    account can open that holds an audio-to-insight.project marker.

    Read only. A marker that cannot be read or parsed skips that project with
    an error naming the file; it never stops the others.
    """
    nc = config.nextcloud
    projects = list(nc.projects)
    if not nc.discover:
        return projects
    listed = {p.name for p in projects}
    found = nextcloud.find_markers(nc.remote, layout.MARKER_NAME, nc.discover_depth)
    for folder in found:
        if folder in listed:
            logger.info("Project %r is in config.yaml; its marker is not read", folder)
            continue
        if any(folder.startswith(other + "/") for other in found if other != folder):
            logger.warning(
                "Ignoring the marker in %r: it is inside another project", folder
            )
            continue
        marker = f"{nc.remote}:{folder}/{layout.MARKER_NAME}"
        try:
            settings = parse_marker(nextcloud.read_text(marker) or "", marker)
            project = make_project(nc.remote, folder)
            project.coding_context = settings.get("coding_context", "")
            project.translate_and_code = settings.get("translate_and_code", True)
        except (ConfigError, nextcloud.NextcloudError) as exc:
            logger.error("Skipping project %r: %s", folder, exc)
            continue
        # Local state is kept per project under its slug, compared without
        # case (macOS): two projects sharing one would mix their files.
        twin = next(
            (p for p in projects if p.slug.casefold() == project.slug.casefold()),
            None,
        )
        if twin is not None:
            logger.error(
                "Skipping project %r: its name is too close to %r (both are "
                "kept on this machine as %r). Rename one of the folders.",
                folder,
                twin.name,
                project.slug,
            )
            continue
        projects.append(project)
    logger.info(
        "Projects this run: %s",
        ", ".join(repr(p.name) for p in projects) or "none found",
    )
    if not projects:
        logger.warning(
            "No project found. A project is a folder that contains the file "
            "%s. Easiest: make new-project NAME=... Or unzip "
            "templates/Project_Template.zip and rename the folder: in %s (in "
            "Nextcloud, share it with this account if it belongs to someone "
            "else).",
            layout.MARKER_NAME,
            nextcloud.local_folder(nc.remote) or "Nextcloud",
        )
    return projects


RUN_LOCK = "run.lock"


def _hold_run_lock(config: Config):
    """This machine's run lock, or None if another run on this Mac holds it.

    Lock notes in Processing keep machines apart, but a note from this same
    machine counts as left over from a crash, so two runs on one Mac (a
    scheduled run and a `make run`) would share staging folders and delete
    each other's files. The operating system releases the lock when the
    process ends, however it ends."""
    path = Path(config.state_dir) / RUN_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()} {_now().isoformat(timespec='seconds')}\n")
    handle.flush()
    return handle


def run_once(
    config: Config,
    dry_run: bool = False,
    translate_only: bool = False,
    code_only: bool = False,
) -> int:
    lock = None
    _SERVER_COPY["works"] = True  # each run tries the copy on the server again
    if not dry_run:
        lock = _hold_run_lock(config)
        if lock is None:
            logger.error(
                "Another run is still going on this computer (see %s). This one "
                "stops without doing anything; run again when it has finished.",
                Path(config.state_dir) / RUN_LOCK,
            )
            return 1
    try:
        return _run_once(
            config, dry_run, translate_only=translate_only, code_only=code_only
        )
    finally:
        # The language ID worker, if one kept its models loaded for the run.
        language_id.close()
        if lock is not None:
            lock.close()


def _orphaned_outbox(config: Config) -> None:
    """Transcripts waiting on this Mac to upload whose recording was not
    seen this run (its project was removed, unshared or renamed). They are
    never deleted automatically, so they are named every run until a person
    decides: the audio and transcript are participant data on a laptop."""
    staging = Path(config.staging_dir)
    if not staging.exists():
        return
    for sentinel in sorted(staging.rglob(state.SENTINEL_NAME)):
        pending = state.pending_upload(sentinel.parent)
        if not pending:
            continue
        key = (pending.get("project", "?"), pending.get("source_file", "?"))
        if key in _SEEN:
            continue
        logger.warning(
            "A transcript of %s (%s) waits on this computer to upload, but its "
            "recording was not found this run. Its files, with the audio, are "
            "in %s: upload them by hand or delete the folder.",
            key[1],
            key[0],
            sentinel.parent,
        )


def _run_once(
    config: Config,
    dry_run: bool = False,
    translate_only: bool = False,
    code_only: bool = False,
) -> int:
    nc = config.nextcloud
    nextcloud.use_password_from_env(nc.remote)
    nextcloud.check_connection(nc.remote)

    # Leftovers of a run that was killed outright (no audio may linger).
    housekeeping.clean_staging(config.staging_dir, dry_run=dry_run)

    projects = discover_projects(config)
    # Every project's Recordings is read only before anything is written
    # anywhere, so no project's folder settings can point another's writes
    # into it.
    for project in projects:
        nextcloud.protect_read_only(project.path("recordings"))
    processed = 0
    translate_step.start()
    coding_step.start()
    _SUMMARY.clear()
    _SEEN.clear()
    complete = True
    for project in projects:
        try:
            processed += run_project(
                config,
                project,
                dry_run=dry_run,
                translate_only=translate_only,
                code_only=code_only,
            )
        except nextcloud.ReadOnlyViolation:
            raise  # always a bug: stop everything
        except Exception as exc:  # one project must not stop the others
            complete = False
            logger.exception(
                "%s: stopped for this run after the error above; the other "
                "projects go on. The next run tries it again.",
                project.name,
            )
            if not dry_run:
                _presence(config, project, "failed", state.short_error(str(exc)))

    if complete and not (translate_only or code_only):  # recordings reached
        _orphaned_outbox(config)
    logger.info(
        "Run complete: %d transcribed across %d project(s)",
        processed,
        len(projects),
    )
    if not dry_run:
        # Only when something finished or needs a person: an hourly run
        # with nothing new stays quiet.
        news = notify.run_message(_SUMMARY)
        if news:
            notify.send(*news)
    return 0


def forget(name: str, drop_bench: bool = False, confirm: bool = False) -> int:
    """CLI entry for housekeeping.forget_project(). Never touches Nextcloud."""
    try:
        config = Config.load()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    project = Project(remote=config.nextcloud.remote, name=name.strip("/"))
    report = housekeeping.forget_project(
        project.name,
        project.slug,
        config.data_dir / "staging",
        config.log_path.parent,
        config.bench_path,
        drop_bench=drop_bench,
        confirm=confirm,
    )
    verb = "Removed" if confirm else "Would remove"
    bench_verb = verb if drop_bench else "Keeping"
    print(f"Project {project.name!r} on this machine (Nextcloud is not touched):")
    print(f"  {verb} {report['staging_files']} local record file(s)")
    print(f"  {verb} {report['log_lines']} log line(s) naming it")
    print(f"  {bench_verb} {report['bench_rows']} benchmark row(s)")
    if not confirm:
        print("Nothing changed. Unshare the project first, then repeat with --confirm.")
    return 0


def run(
    dry_run: bool = False, translate_only: bool = False, code_only: bool = False
) -> int:
    """One run: everything waiting, then exit."""
    try:
        config = Config.load()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2

    _setup_file_logging(config)
    try:
        return run_once(
            config, dry_run=dry_run, translate_only=translate_only, code_only=code_only
        )
    except nextcloud.ReadOnlyViolation:
        raise  # always a bug: the full traceback, to be fixed
    except nextcloud.NextcloudError as exc:
        # Offline, VPN off, a changed password: one clear message, not a
        # traceback (an hourly scheduled run would log one every hour).
        logger.error("%s", exc)
        return 3
    except KeyboardInterrupt:
        logger.warning(
            "Stopped (Ctrl+C or a stop request). Nothing is lost: the next run "
            "on this machine goes on from where this one stopped."
        )
        return 130

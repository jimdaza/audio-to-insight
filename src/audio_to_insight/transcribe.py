"""WhisperX wrapper: transcription, alignment, diarization, in stages.

Runs audio_to_insight.whisperx_runner as a subprocess (see its docstring):
a process that dies cannot take the orchestrator down with it, and the
runner keeps a checkpoint after each stage.

Failures, and what they cost:

  - Alignment or diarization fails inside the runner (no alignment model for
    the language, an un-accepted pyannote licence): that stage is skipped and
    recorded, the transcript is kept. No second transcription.
  - The runner process dies (killed for memory, a native crash) during
    alignment or diarization: restarted once, reusing the checkpoints and
    leaving out the stage that died. No second transcription.
  - It dies during transcription itself: the recording fails; the pipeline's
    failure notes retry it on a later run.
  - A run stopped or failed after the transcription was saved: the next
    attempt reuses it (same audio bytes and settings only).

The GPU engines (owner's decisions 2026-10-09): engine="whispermlx" (Whisper
on the Apple GPU, mlx_runner.py, venv-whispermlx) or engine="omnilingual"
(Meta's Omnilingual ASR, omni_runner.py, venv-omnilingual) transcribes
first, and whisperx_runner continues from its checkpoint with alignment and
diarization, so every engine's output goes through the same steps and the
same DOCX. If a GPU engine fails, or its environment is missing, the next one
in its chain takes over: omnilingual -> whispermlx -> WhisperX on the CPU in
float32; whispermlx -> WhisperX. `engine_fallback` says why. On a machine
without the Apple GPU (the Linux VM) Omnilingual runs on the CPU and
WhisperX takes over directly (platforms.py).

Everything skipped is recorded in the result, so the benchmark and the DOCX
header say honestly what was and was not applied.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from audio_to_insight import config, modelpack, platforms

logger = logging.getLogger(__name__)

MLX_RUNNER = Path(__file__).resolve().parent / "mlx_runner.py"
OMNI_RUNNER = Path(__file__).resolve().parent / "omni_runner.py"
# What takes over when a GPU engine fails; WhisperX on the CPU is always last.
FALLBACKS = {"omnilingual": ["omnilingual", "whispermlx"], "whispermlx": ["whispermlx"]}
# Engines that need the Apple GPU: left out of the chain elsewhere.
APPLE_GPU_ONLY = ("whispermlx",)


def chain(engine: str) -> list[str]:
    """The engines tried before WhisperX on the CPU, on this machine."""
    tried = FALLBACKS.get(engine, [])
    if platforms.apple_gpu():
        return list(tried)
    return [e for e in tried if e not in APPLE_GPU_ONLY]


# The time budget of one recording (transcribe.run): 20x its length, at
# least 30 minutes, and never beyond this, two hours under the lock note's
# age limit (state.LOCK_STALE_HOURS = 24).
MAX_BUDGET = 22 * 3600
UNKNOWN_LENGTH_BUDGET = 6 * 3600

# whisperx 3.8's default, named explicitly so the command records it. Gated on
# Hugging Face: the token's account must have accepted its terms. With the
# speaker model pack installed, its folder is passed instead, and no token
# is needed (modelpack.diarize_model).
DIARIZE_MODEL = modelpack.HUB_ID


class TranscriptionError(RuntimeError):
    pass


@dataclass
class TranscriptionResult:
    json_path: Path
    output_dir: Path
    language: str | None
    diarized: bool
    aligned: bool
    n_segments: int
    n_speakers: int
    audio_seconds: float
    wall_seconds: float
    stage_seconds: dict[str, float] = field(default_factory=dict)
    fallback_reason: str | None = None
    peak_rss_mb: float | None = None
    versions: dict[str, str | None] = field(default_factory=dict)
    diarize_device: str | None = None  # where diarization actually ran
    # Stages taken from a saved checkpoint instead of computed in this run.
    reused_stages: list[str] = field(default_factory=list)
    # Seconds of audio per Whisper chunk, and how many of the transcription's
    # segments the 448-token text limit cut off (text is missing there).
    chunk_size: int = 30
    asr_segments: int | None = None
    cut_off_segments: int = 0
    # The engine that actually transcribed, where, and why not the GPU one.
    engine: str = "whisperx"
    engine_device: str = "cpu"
    engine_fallback: str | None = None
    # The GPU engine's own figures (mlx_runner): seconds, peak_rss_mb,
    # gpu_peak_mb, model_repo, precision.
    engine_report: dict = field(default_factory=dict)

    @property
    def real_time_factor(self) -> float | None:
        if not self.audio_seconds:
            return None
        return round(self.wall_seconds / self.audio_seconds, 3)


def audio_duration(path: Path) -> float:
    """Duration in seconds via ffprobe. Needed for the real-time factor."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return float(result.stdout.strip())
    except (subprocess.SubprocessError, ValueError) as exc:
        logger.warning("Could not read duration of %s: %s", path.name, exc)
        return 0.0


PCM_NAME = ".audio16k.wav"


def pcm_copy(audio: Path, work_dir: Path) -> Path | None:
    """The recording as 16 kHz mono 16-bit PCM, decoded once and read by
    language ID and every engine, instead of each decoding the original
    again. The samples are the ones each made itself: the same ffmpeg
    conversion, and decoding this file again changes nothing (checked: byte
    for byte). Checkpoints and output names still come from the original.
    None if ffmpeg cannot read it: then each decodes the original and
    reports its own error."""
    pcm = work_dir / PCM_NAME
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(audio),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(pcm),
            ],
            check=True,
            capture_output=True,
            timeout=3600,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(
            "No 16 kHz copy of %s (%s); each step decodes it", audio.name, exc
        )
        pcm.unlink(missing_ok=True)
        return None
    return pcm


def _build_command(
    audio: Path,
    output_dir: Path,
    *,
    model: str,
    compute_type: str,
    batch_size: int,
    threads: int | None,
    language: str | None,
    diarize: bool,
    diarize_device: str = "cpu",
    chunk_size: int = 30,
    no_align: bool = False,
    min_speakers: int | None,
    max_speakers: int | None,
    resume: bool = False,
    engine: str = "whisperx",
    pcm: Path | None = None,
) -> list[str]:
    """The runner command. The Hugging Face token travels in the environment
    (HF_TOKEN), never on the command line, where `ps` would show it."""
    cmd = [
        sys.executable,
        "-m",
        "audio_to_insight.whisperx_runner",
        str(audio),
        str(output_dir),
        "--model",
        model,
        "--compute-type",
        compute_type,
        "--batch-size",
        str(batch_size),
        "--diarize-model",
        modelpack.diarize_model(),
        "--diarize-device",
        diarize_device,
        "--chunk-size",
        str(chunk_size),
    ]
    if threads:
        # Otherwise whisperx's own default, as the predecessor script used.
        cmd += ["--threads", str(threads)]
    if language:
        cmd += ["--language", language]
    if no_align:
        cmd += ["--no-align"]
    if diarize:
        cmd += ["--diarize"]
        if min_speakers:
            cmd += ["--min-speakers", str(min_speakers)]
        if max_speakers:
            cmd += ["--max-speakers", str(max_speakers)]
    if resume:
        cmd += ["--resume"]
    if engine != "whisperx":
        cmd += ["--engine", engine]
    if pcm:
        cmd += ["--pcm", str(pcm)]
    return cmd


def side_python(engine: str) -> Path:
    """The Python of an engine's own environment (scripts/native.sh on a
    Mac; built into the image on the VM)."""
    return config.envs_dir() / f"venv-{engine}" / "bin" / "python"


def mlx_python() -> Path:
    return side_python("whispermlx")


def _omni_command(
    audio: Path,
    output_dir: Path,
    *,
    model: str,
    precision: str,
    language: str,
    pcm: Path | None = None,
) -> list[str]:
    """Omnilingual: omni_runner.py in venv-omnilingual, always with --resume.
    The language is language ID's: CTC models detect none. On the Apple GPU
    on a Mac, on the CPU elsewhere."""
    cmd = [
        str(side_python("omnilingual")),
        "-I",
        str(OMNI_RUNNER),
        str(audio),
        str(output_dir),
        "--language",
        language,
        "--model",
        model,
        "--precision",
        precision,
        "--device",
        platforms.device(),
        "--resume",
    ]
    if pcm:
        cmd += ["--pcm", str(pcm)]
    return cmd


def _mlx_command(
    audio: Path,
    output_dir: Path,
    *,
    model: str,
    precision: str,
    language: str | None,
    chunk_size: int,
    pcm: Path | None = None,
) -> list[str]:
    """The GPU transcription: mlx_runner.py in venv-whispermlx. Always with
    --resume, so a transcription saved by an earlier attempt is kept."""
    cmd = [
        str(mlx_python()),
        "-I",
        str(MLX_RUNNER),
        str(audio),
        str(output_dir),
        "--model",
        model,
        "--precision",
        precision,
        "--chunk-size",
        str(chunk_size),
        "--resume",
    ]
    if language:
        cmd += ["--language", language]
    if pcm:
        cmd += ["--pcm", str(pcm)]
    return cmd


# A tqdm progress bar ("Transcribing:  2%|...| 1/61 [00:05<05:53, 5.89s/seg]").
# whispermlx draws one per chunk, and its "Progress: x%" and "Detected
# language" messages arrive glued to the end of a bar. The bar itself is never
# logged; whatever follows it is handled like any other line.
_BAR = re.compile(r"[^|\r\n]*\d+%\|[^|]*\|[^\]\r\n]*\]")

# Progress is logged every this many percent.
PROGRESS_STEP = 5


def _without_bar(line: str) -> str:
    return _BAR.sub("", line).strip()


def _is_progress(line: str) -> int | None:
    """The percentage of a 'Progress: 12.34%...' line, else None."""
    if not line.startswith("Progress:"):
        return None
    try:
        return int(float(line.split()[1].rstrip(".%")))
    except (IndexError, ValueError):
        return None


# whisperx's own log lines carry a second timestamp; the log has one already.
_OWN_TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d - ")

# pyannote warns at import, at length, that torchcodec cannot load: torchcodec
# 0.7 supports FFmpeg 4 to 7, and Homebrew ships FFmpeg 8. It is not needed:
# whisperx decodes audio with the ffmpeg command and hands pyannote the
# waveform in memory. Owner's decision: collapse it, do not install FFmpeg 7.
TORCHCODEC_NOTE = (
    "torchcodec unavailable (FFmpeg version); not needed, whisperx passes "
    "audio to pyannote in memory"
)

# whisperx quotes the segment's words when alignment fails for it. Logs hold
# no interview content, so the quote is removed before the line is logged.
_SEGMENT_QUOTE = re.compile(r'segment \(".*"\)')


def _without_content(line: str) -> str:
    return _SEGMENT_QUOTE.sub("segment (text withheld)", line)


# Lightning converts whisperx's bundled VAD checkpoint (saved with 1.5.4) in
# memory on every load and suggests rewriting the file. Never do that: it would
# change an installed, pinned package.
LIGHTNING_NOTE = "VAD checkpoint upgraded in memory by Lightning (harmless)"

# Some wav2vec2 alignment models (Arabic's, for one) still carry the training
# option gradient_checkpointing in their config, and transformers warns that
# passing it is deprecated, over two long lines. It only matters for training;
# alignment is unaffected. Collapsed to one line.
CHECKPOINTING_NOTE = (
    "alignment model config has a training-only option (gradient_checkpointing); "
    "transformers' deprecation warning, harmless"
)


# Models load offline once they are on the Mac: no request to Hugging Face,
# not even a check for a newer version (owner, 2026-10-26: new models yes,
# any other data no). A runner that finds a model missing exits with
# MISSING_MODEL_EXIT (whisperx_runner.missing_offline), and the same step
# runs once more online, to fetch it; with --resume nothing is redone.
MISSING_MODEL_EXIT = 7
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
# DKFZ's Dienst network blocks some downloads (owner, 2026-10-28).
NETWORK_HINT = (
    "If this computer is on a network that blocks downloads (at DKFZ: Dienst), "
    "connect to another network (eduroam, a guest network, home) for this "
    "one download, then run again; the model is then kept here."
)


def _invoke(cmd: list[str], timeout: int) -> tuple[bool, str, str | None]:
    """Run a runner offline; online once more only to fetch a missing model.

    Returns (ok, error text, the stage it was in when it ended)."""
    started = time.monotonic()
    ok, message, stage, code = _run_runner(cmd, timeout, offline=True)
    if code != MISSING_MODEL_EXIT:
        return ok, message, stage
    logger.info(
        "A model this step needs is not on this computer yet: downloading it "
        "(once; later runs load it without any network access)"
    )
    left = max(60, int(timeout - (time.monotonic() - started)))
    ok, message, stage, _ = _run_runner(cmd, left, offline=False)
    if not ok:
        message = f"{message} (downloading a model failed. {NETWORK_HINT})"
    return ok, message, stage


def _run_runner(
    cmd: list[str], timeout: int, offline: bool = True
) -> tuple[bool, str, str | None, int | None]:
    """Run the runner, showing its progress live.

    Returns (ok, error text, the stage it was in when it ended, exit code).

    Output appears line by line as it arrives, so a long run shows what it
    is doing. Transcribed segments ("Transcript: [...] text") are printed
    only to an interactive terminal, never to the log file or a journal:
    logs hold no interview content. Progress bars are dropped, percentages
    are thinned to every 5% (PROGRESS_STEP), and known harmless noise (the
    torchcodec warning) is collapsed to one line.
    """
    logger.info("Running %s", " ".join(cmd))  # no secret is on it
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for name in OFFLINE_ENV:
        env.pop(name, None)
    if offline:
        env.update(OFFLINE_ENV)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        env=env,
    )
    timed_out = threading.Event()

    def _kill():
        timed_out.set()
        proc.kill()

    timer = threading.Timer(timeout, _kill)
    timer.start()
    tail: deque[str] = deque(maxlen=15)
    last_step = -1
    last_stage: str | None = None
    in_torchcodec = False
    said_checkpointing = False
    pending: str | None = None  # a "...: UserWarning:" header, held one line
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            # tqdm redraws with carriage returns; keep the latest state, and
            # drop the bar itself (before the transcript check below, so a
            # transcript line glued to a bar is never logged).
            line = _without_bar(raw.rstrip("\n").split("\r")[-1])
            if not line:
                continue
            if line.startswith("STAGE "):
                last_stage = line.split(" ", 1)[1].strip()
                last_step = -1
                logger.info("  whisperx: stage: %s", last_stage)
                continue
            if line.startswith("Transcript:"):
                # Only to a person watching: an unattended run's stdout goes
                # to a log file (launchd, cron), which would keep it.
                if sys.stdout.isatty():
                    print(f"  {line}", flush=True)
                continue
            line = _OWN_TIMESTAMP.sub("", line)
            if in_torchcodec:
                if "end of libtorchcodec loading traceback" in line:
                    in_torchcodec = False
                    logger.info("  whisperx: %s", TORCHCODEC_NOTE)
                continue
            if "torchcodec is not installed correctly" in line:
                in_torchcodec, pending = True, None
                continue
            if pending is not None:
                logger.info("  whisperx: %s", pending[:300])
                pending = None
            if line.endswith("UserWarning:"):
                pending = line
                continue
            if line == "warnings.warn(":
                continue
            if "Lightning automatically upgraded your loaded checkpoint" in line:
                line = LIGHTNING_NOTE
            if "gradient_checkpointing" in line:
                if said_checkpointing:
                    continue
                said_checkpointing, line = True, CHECKPOINTING_NOTE
            line = _without_content(line)
            percent = _is_progress(line)
            if percent is not None:
                if percent // PROGRESS_STEP == last_step:
                    continue
                last_step = percent // PROGRESS_STEP
            elif line.startswith("Progress"):
                continue
            else:
                # Kept for the error message; progress lines would crowd out
                # the lines that explain a failure.
                tail.append(line)
            logger.info("  whisperx: %s", line[:300])
        if pending is not None:
            logger.info("  whisperx: %s", pending[:300])
        returncode = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if timed_out.is_set():
        return False, f"whisperx exceeded the {timeout}s timeout", last_stage, None
    if returncode != 0:
        message = f"{describe_exit(returncode)}\n" + "\n".join(tail)
        return False, message, last_stage, returncode
    return True, "", last_stage, 0


def _gist(message: str) -> str:
    """First line of an _invoke failure message: the exit description, or
    the last error line, short enough for a log line and the DOCX header."""
    lines = [line.strip() for line in message.strip().splitlines() if line.strip()]
    if not lines:
        return "no error output"
    first = lines[0]
    errors = [line for line in lines[1:] if "Error" in line or "error" in line]
    if errors and "killed" not in first:
        first = f"{first}; {errors[-1]}"
    return first[:240]


def describe_exit(code: int) -> str:
    """Say what a whisperx exit code means. A process killed from outside
    leaves no Python traceback, so the code is the only evidence."""
    if code in (-9, 137):
        return (
            f"whisperx was killed (exit {code}): almost certainly out of memory. "
            "Close other apps and run it again."
        )
    if code < 0:
        return f"whisperx was stopped by signal {-code}"
    return f"whisperx exited with status {code}"


def run(
    audio: Path,
    output_dir: Path,
    *,
    model: str = "large-v3",
    compute_type: str = "float32",
    batch_size: int = 8,
    threads: int | None = None,
    language: str | None = None,
    diarize: bool = True,
    diarize_device: str = "cpu",
    chunk_size: int = 30,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    languages_without_alignment: list[str] | None = None,
    timeout_per_audio_second: float = 20.0,
    engine: str = "whisperx",
    precision: str = "float16",
    omni_model: str = "omniASR_CTC_1B_v2",
    omni_precision: str = "bfloat16",
    detected_language: str | None = None,
    allow_fallback: bool = True,
    pcm: Path | None = None,
) -> TranscriptionResult:
    """Transcribe one file in stages; see the module docstring.

    allow_fallback=False: if the GPU engine fails, raise instead of letting
    the next engine transcribe (a forced run whose fallback's output exists
    already would only throw it away)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = audio_duration(audio)
    # Generous: 20x realtime, floor of 30 minutes. A run that hits this is hung,
    # not slow.
    # One budget for the whole recording, shared by every engine tried and
    # the restart: each call gets what is left. Kept under the lock note's
    # age limit, so no other machine takes the recording over while this
    # one is still on it. Unknown length (ffprobe failed): a generous fixed
    # budget, not the 30-minute floor that would cut a long CPU run short.
    budget = (
        max(1800, int(duration * timeout_per_audio_second))
        if duration
        else UNKNOWN_LENGTH_BUDGET
    )
    deadline = time.monotonic() + min(budget, MAX_BUDGET)

    def left() -> int:
        return max(60, int(deadline - time.monotonic()))

    no_align = bool(language and language in (languages_without_alignment or []))

    options = {
        "model": model,
        "compute_type": compute_type,
        "batch_size": batch_size,
        "threads": threads,
        "language": language,
        "diarize": diarize,
        "diarize_device": diarize_device,
        "chunk_size": chunk_size,
        "min_speakers": min_speakers,
        "max_speakers": max_speakers,
        "no_align": no_align,
        "pcm": pcm,
    }
    started = time.monotonic()
    engine_used, reasons = "whisperx", []
    tried = chain(engine)
    for gpu in tried if allow_fallback else tried[:1]:
        if gpu == "omnilingual":
            gpu_precision = omni_precision
            command = None
            if detected_language:
                command = _omni_command(
                    audio,
                    output_dir,
                    model=omni_model,
                    precision=omni_precision,
                    language=detected_language,
                    pcm=pcm,
                )
        else:
            gpu_precision = precision
            command = _mlx_command(
                audio,
                output_dir,
                model=model,
                precision=precision,
                language=language,
                chunk_size=chunk_size,
                pcm=pcm,
            )
        if command is None:
            reasons.append(f"{gpu}: no agreed language to transcribe in")
        elif not side_python(gpu).exists():
            reasons.append(
                f"{gpu} is not installed on {platforms.machine()} (run: make update)"
            )
        else:
            ok, message, _ = _invoke(command, left())
            if ok:
                engine_used = gpu
                options.update(engine=gpu, compute_type=gpu_precision)
                if gpu == "omnilingual":
                    # The checkpoint's model and language: Omnilingual's, and
                    # the one language ID agreed on (else no checkpoint match).
                    options.update(model=omni_model, language=detected_language)
                break
            reasons.append(f"{gpu} failed: {_gist(message)}")
        logger.warning("%s: %s. Trying the next engine.", audio.name, reasons[-1])
    fallback = "; ".join(reasons) or None
    if fallback and not allow_fallback:
        raise TranscriptionError(
            f"{engine} could not transcribe {audio.name} ({fallback}); "
            "no other engine was tried"
        )
    if fallback:
        logger.warning(
            "%s: transcribing with %s instead of %s.",
            audio.name,
            "WhisperX on the CPU (float32)"
            if engine_used == "whisperx"
            else engine_used,
            engine,
        )
    # Always offer the runner its checkpoints: a transcription saved by an
    # earlier, interrupted or failed attempt on this machine is reused if it
    # was made from the same audio and settings.
    ok, message, stage = _invoke(
        _build_command(audio, output_dir, resume=True, **options), left()
    )
    died_in: str | None = None
    if not ok and stage in ("alignment", "diarization", "writing"):
        # The transcription is checkpointed: finish without the stage that
        # died, instead of transcribing again.
        died_in = stage
        logger.warning(
            "whisperx stopped during %s (%s); finishing from the saved "
            "transcription without it.",
            stage,
            _gist(message),
        )
        if stage == "alignment":
            options["no_align"] = True
        elif stage == "diarization":
            options["diarize"] = False
        ok, message, stage = _invoke(
            _build_command(audio, output_dir, resume=True, **options), left()
        )
    if not ok:
        raise TranscriptionError(
            f"whisperx failed on {audio.name} during {stage or 'start-up'}. {message}"
        )
    wall = round(time.monotonic() - started, 1)

    report = {}
    try:
        report = json.loads((output_dir / ".stages.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("No stage report from the runner for %s", audio.name)
    skipped = [s for s in report.get("skipped", []) if "not requested" not in s]
    if died_in:
        skipped.insert(
            0,
            f"{died_in} skipped: whisperx stopped during it ({_gist(message) or 'see log'})",
        )

    json_path = output_dir / f"{audio.stem}.json"
    if not json_path.exists():
        raise TranscriptionError(
            f"whisperx reported success but {json_path.name} was not written."
        )
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TranscriptionError(f"{json_path.name} is not valid JSON: {exc}") from exc

    segments = data.get("segments", [])
    speakers = {s.get("speaker") for s in segments if s.get("speaker")}
    if not segments:
        raise TranscriptionError(
            f"{audio.name} produced zero segments. The audio may be silent or "
            "the download may have been incomplete."
        )

    result = TranscriptionResult(
        json_path=json_path,
        output_dir=output_dir,
        language=data.get("language") or report.get("language") or language,
        diarized=bool(report.get("diarized", diarize)) and bool(speakers),
        aligned=bool(report.get("aligned", not no_align)),
        n_segments=len(segments),
        n_speakers=len(speakers),
        audio_seconds=duration,
        wall_seconds=wall,
        stage_seconds=report.get("stage_seconds", {}),
        fallback_reason="; ".join(skipped) or None,
        peak_rss_mb=report.get("peak_rss_mb"),
        versions=report.get("versions", {}),
        diarize_device=report.get("diarize_device", diarize_device),
        reused_stages=report.get("reused_stages", []),
        chunk_size=int(report.get("chunk_size", chunk_size)),
        asr_segments=report.get("asr_segments"),
        cut_off_segments=int(report.get("cut_off_segments") or 0),
        engine=engine_used,
        engine_device=(report.get("engine_report") or {}).get("device") or "cpu",
        engine_fallback=fallback,
        engine_report=report.get("engine_report") or {},
    )
    if result.cut_off_segments:
        logger.warning(
            "Cut off: %d of %s segments of %s stopped at Whisper's text limit; "
            "text is missing there. A shorter chunk (transcription.chunk_size, "
            "now %d s) usually fixes it.",
            result.cut_off_segments,
            result.asr_segments or "?",
            audio.name,
            result.chunk_size,
        )

    # These formats are noise for this workflow.
    for junk in list(output_dir.glob("*.tsv")) + list(output_dir.glob("*.vtt")):
        junk.unlink(missing_ok=True)

    logger.info(
        "Transcribed %s: %d segments, %d speaker(s), %s, RTF %.2f, stages %s, "
        "peak memory %s MB",
        output_dir / audio.name,
        result.n_segments,
        result.n_speakers,
        result.language,
        result.real_time_factor or 0,
        result.stage_seconds,
        result.peak_rss_mb,
    )
    return result

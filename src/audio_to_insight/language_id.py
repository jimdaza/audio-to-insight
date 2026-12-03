"""Language ID before transcription: which engine gets the recording.

Owner's decision (2026-10-09): the language is detected from the audio,
never taken from a project marker. Two detectors, VoxLingua107 and Whisper's
own detection, must agree; otherwise the verdict is UNCERTAIN, the recording
goes to Whisper, and RUN_REPORT.txt says so.

The detectors run in their own pinned environment (~/audio-to-insight/
system/venv-lid, requirements/lid.lock.txt; SpeechBrain does not belong in the
pipeline's environment) as a subprocess: lid_runner.py. This side makes the
16 kHz mono copy it reads, runs it, and reads its JSON (codes and numbers,
no text). The copy and the JSON are deleted afterwards.

Language ID never fails a recording: anything that goes wrong (environment
missing, ffmpeg, a crash, a timeout) gives UNCERTAIN with the reason, and the
recording is transcribed with Whisper, as before.

Models kept loaded (owner's decision, 2026-10-16): on a Mac with at least
KEEP_LOADED_MIN_GB of memory, one lid_runner --serve worker judges every
recording of a run, so VoxLingua107 and Whisper large-v3 are loaded once per
run instead of once per recording. It holds them (several GB: large-v3 in
float32) beside the transcription engine, so a smaller Mac starts one process
per recording, as before. AUDIO_TO_INSIGHT_LID_KEEP_LOADED=1 or 0 overrides.
A worker that fails or times out is stopped; the next recording starts a new
one. close() ends it at the end of the run. The bench row says whether a
recording's time includes loading the models (`models_reused`).
"""

from __future__ import annotations

import json
import logging
import os
import selectors
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from audio_to_insight import config, lid_runner, platforms

logger = logging.getLogger(__name__)

UNCERTAIN = lid_runner.UNCERTAIN
NOT_CHECKED = "NOT CHECKED"
RUNNER = Path(lid_runner.__file__).resolve()
TIMEOUT_SECONDS = 30 * 60
WAV_NAME = ".language_id.wav"
JSON_NAME = ".language_id.json"
KEEP_LOADED_MIN_GB = 24


@dataclass
class LanguageId:
    verdict: str  # a language code, or UNCERTAIN
    voxlingua107: dict[str, Any] = field(default_factory=dict)
    whisper: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None  # why it could not run; the verdict is then UNCERTAIN
    versions: dict[str, Any] = field(default_factory=dict)
    # None: one process per recording; else a kept worker, and whether its
    # models were already loaded (this recording's time excludes loading).
    models_reused: bool | None = None

    @property
    def language(self) -> str | None:
        """The agreed language, or None when uncertain or not checked."""
        return None if self.verdict in (UNCERTAIN, NOT_CHECKED) else self.verdict

    @property
    def checked(self) -> bool:
        return self.verdict != NOT_CHECKED

    @property
    def uncertain(self) -> bool:
        return self.verdict == UNCERTAIN

    def describe(self) -> str:
        """One line for the log, the DOCX header and the run report."""
        if not self.checked:
            return f"not checked ({self.error})"
        if self.error:
            return f"{UNCERTAIN}: language ID did not run ({self.error})"

        def said(d: dict[str, Any]) -> str:
            return f"{d.get('language') or '?'} {d.get('votes') or '?'}"

        both = f"VoxLingua107 {said(self.voxlingua107)}, Whisper {said(self.whisper)}"
        if self.uncertain:
            return f"{UNCERTAIN} ({both})"
        return f"{self.verdict} ({both}, agreed)"

    def row(self) -> dict[str, Any]:
        """For the benchmark row and the local record: codes and numbers."""
        keep = ("language", "votes", "share", "probability", "seconds", "ran_on")

        def pick(d: dict[str, Any]) -> dict[str, Any]:
            return {k: d.get(k) for k in keep if k in d}

        return {
            "verdict": self.verdict,
            "voxlingua107": pick(self.voxlingua107),
            "whisper": pick(self.whisper),
            "seconds": self.seconds,
            "error": self.error,
            "versions": self.versions,
            "models_reused": self.models_reused,
        }


def not_checked(reason: str) -> LanguageId:
    """Language ID skipped on purpose (owner's decision, 2026-10-16: a run
    with ENGINE=whisper forced does not need it; Whisper detects the
    language itself)."""
    return LanguageId(verdict=NOT_CHECKED, error=reason)


def failed(reason: str, seconds: float = 0.0) -> LanguageId:
    return LanguageId(verdict=UNCERTAIN, seconds=seconds, error=reason[:240])


def lid_python() -> Path:
    return config.envs_dir() / "venv-lid" / "bin" / "python"


def _to_wav(audio: Path, wav: Path) -> None:
    """A 16 kHz mono 16-bit copy for the detectors (the local copy is read
    only; the recording in Nextcloud is never touched)."""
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
            str(wav),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )


def _last_line(text: str | None) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else "no error output"


def memory_gb() -> float:
    """This machine's memory in GB, or a container's limit when lower (0
    when it cannot be told)."""
    return platforms.memory_gb()


def keep_loaded() -> bool:
    """Keep the models loaded for the whole run? See the module docstring."""
    choice = os.environ.get("AUDIO_TO_INSIGHT_LID_KEEP_LOADED", "").strip()
    if choice in ("0", "1"):
        return choice == "1"
    return memory_gb() >= KEEP_LOADED_MIN_GB


class WorkerError(Exception):
    pass


class MissingModel(WorkerError):
    """A model is not on this Mac yet; offline, it could not be fetched."""


# Offline unless a model must be fetched (transcribe.OFFLINE_ENV): no request
# to Hugging Face once both detectors are on the Mac.
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def _env(offline: bool) -> dict[str, str]:
    env = dict(os.environ)
    for name in OFFLINE_ENV:
        env.pop(name, None)
    if offline:
        env.update(OFFLINE_ENV)
    return env


class _Worker:
    """One lid_runner --serve process, kept for the run."""

    def __init__(self, python: Path):
        # Its stderr (library notices, no text) goes to a temporary file, so
        # a full pipe can never stall it; its last line explains a failure.
        self.stderr = tempfile.TemporaryFile()  # noqa: SIM115 - closed in close()
        self.proc = subprocess.Popen(
            [
                str(python),
                "-I",
                str(RUNNER),
                "--serve",
                "--models",
                str(config.home_dir() / "models"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            bufsize=0,
            env=_env(offline=True),
        )
        self.buffer = b""

    def alive(self) -> bool:
        return self.proc.poll() is None

    def _last_error(self) -> str:
        self.stderr.seek(0)
        return _last_line(self.stderr.read()[-4000:].decode("utf-8", "replace"))

    def ask(self, wav: Path, out: Path, timeout: float) -> None:
        """One recording; returns once `out` is written, else raises."""
        job = {"wav": str(wav), "out": str(out), "windows": 5}
        try:
            self.proc.stdin.write((json.dumps(job) + "\n").encode())
            self.proc.stdin.flush()
        except OSError as exc:
            raise WorkerError(f"stopped: {self._last_error()}") from exc
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as sel:
            sel.register(self.proc.stdout, selectors.EVENT_READ)
            while True:
                while b"\n" in self.buffer:
                    line, self.buffer = self.buffer.split(b"\n", 1)
                    text = line.decode("utf-8", "replace")
                    if text.startswith(lid_runner.REPLY):
                        answer = json.loads(text[len(lid_runner.REPLY) :])
                        if answer.get("missing_model"):
                            raise MissingModel(str(answer.get("error")))
                        if not answer.get("ok"):
                            raise WorkerError(str(answer.get("error")))
                        return
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired("lid_runner --serve", timeout)
                if not sel.select(timeout=min(left, 5)):
                    continue
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    self.proc.wait(timeout=30)
                    raise WorkerError(
                        f"exit {self.proc.returncode}: {self._last_error()}"
                    )
                self.buffer += chunk

    def close(self) -> None:
        try:
            if self.alive():
                self.proc.stdin.close()
                try:
                    self.proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=30)
        except OSError:
            self.proc.kill()
        finally:
            self.stderr.close()


_worker: _Worker | None = None


def close() -> None:
    """End the kept worker, if any (end of the run). Never raises."""
    global _worker
    if _worker is not None:
        worker, _worker = _worker, None
        try:
            worker.close()
        except Exception:  # the run is over either way
            logger.debug("language ID worker did not close cleanly", exc_info=True)


def _with_worker(python: Path, wav: Path, out: Path) -> None:
    """Judge one recording with the kept worker, starting it if needed. A
    worker that failed is stopped; the next recording starts a new one."""
    global _worker
    if _worker is None or not _worker.alive():
        close()
        _worker = _Worker(python)
    try:
        _worker.ask(wav, out, TIMEOUT_SECONDS)
    except BaseException:
        if _worker is not None:
            _worker.proc.kill()
        close()
        raise


def _one_shot(python: Path, wav: Path, out: Path, offline: bool):
    return subprocess.run(
        [
            str(python),
            "-I",
            str(RUNNER),
            str(wav),
            str(out),
            "--models",
            str(config.home_dir() / "models"),
        ],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=TIMEOUT_SECONDS,
        check=False,
        env=_env(offline),
    )


def run(audio: Path, work_dir: Path, pcm: Path | None = None) -> LanguageId:
    """Detect the language of a local audio file. Never raises.

    `pcm`: the recording's 16 kHz mono copy, if the pipeline made one
    (transcribe.pcm_copy); it is read, not made again, and left in place."""
    python = lid_python()
    if not python.exists():
        return failed("its environment is not installed; run: make update")
    wav, out = pcm or work_dir / WAV_NAME, work_dir / JSON_NAME
    started = time.monotonic()
    kept = keep_loaded()
    try:
        if pcm is None:
            _to_wav(audio, wav)
        once = not kept
        if kept:
            try:
                _with_worker(python, wav, out)
            except MissingModel:
                once = True  # fetch it once, online, in a process of its own
        if once:
            proc = _one_shot(python, wav, out, offline=True)
            if proc.returncode == lid_runner.MISSING_MODEL_EXIT:
                logger.info(
                    "Language ID: a model is not on this computer yet: downloading it (once)"
                )
                proc = _one_shot(python, wav, out, offline=False)
                if proc.returncode != 0:
                    from audio_to_insight.transcribe import NETWORK_HINT

                    return failed(
                        f"downloading a model failed: {_last_line(proc.stderr)}. "
                        + NETWORK_HINT,
                        round(time.monotonic() - started, 1),
                    )
            if proc.returncode != 0:
                return failed(
                    f"exit {proc.returncode}: {_last_line(proc.stderr)}",
                    round(time.monotonic() - started, 1),
                )
        seconds = round(time.monotonic() - started, 1)
        found = json.loads(out.read_text(encoding="utf-8"))
        return LanguageId(
            verdict=str(found.get("verdict") or UNCERTAIN),
            voxlingua107=found.get("voxlingua107") or {},
            whisper=found.get("whisper_large_v3") or {},
            seconds=seconds,
            versions=found.get("versions") or {},
            models_reused=bool(found.get("models_reused")) if kept else None,
        )
    except subprocess.TimeoutExpired:
        return failed(f"timeout after {TIMEOUT_SECONDS} s", TIMEOUT_SECONDS)
    except WorkerError as exc:
        return failed(str(exc), round(time.monotonic() - started, 1))
    except subprocess.CalledProcessError as exc:
        return failed(f"ffmpeg could not read the audio: {_last_line(exc.stderr)}")
    except (OSError, ValueError) as exc:
        return failed(f"{type(exc).__name__}: {exc}")
    finally:
        if pcm is None:
            wav.unlink(missing_ok=True)
        out.unlink(missing_ok=True)

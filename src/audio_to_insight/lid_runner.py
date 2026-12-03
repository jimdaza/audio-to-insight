"""Which language is this recording? Two independent detectors, no marker.

Run as a script by the language ID environment (~/audio-to-insight/system/venv-lid,
pinned in requirements/lid.lock.txt), never imported by the pipeline's own
environment, which has no SpeechBrain. Standalone on purpose: only the
standard library and numpy at import time, so `python -I` can run it, and the
try-out (lab/asr_trial/lid.py) and the tests import it by path.

    python -I lid_runner.py WAV OUT_JSON [--windows 5] [--models DIR]
    python -I lid_runner.py --serve [--models DIR]

--serve keeps both models loaded for a whole run (owner's decision,
2026-10-16): one JSON request per line on stdin ({"wav", "out", "windows"}),
one reply per line on stdout, prefixed REPLY (see serve()). Each recording is
judged exactly as in a one-shot call; only the loading is shared.

WAV: 16 kHz mono 16-bit PCM (language_id.py makes it with ffmpeg). The
recording is sampled at several points spread over its length (the loudest
stretch near each point, so silence is not judged), and each sample is judged
by:

  VoxLingua107  SpeechBrain's audio language ID (107 languages, Apache-2.0),
                on 10 s stretches;
  Whisper       large-v3's own detection, on 30 s stretches: on the Apple
                GPU (mlx-whisper, float16, the same files transcription
                reads) on an Apple Silicon Mac; on the CPU (faster-whisper,
                float32) everywhere else: the Linux VM, an Intel Mac
                (owner, 2026-10-28: one copy of Whisper per machine; GPU
                wherever MLX runs, the CPU wherever it does not).

Each detector's answer is its majority over the samples. Verdict: the
language when both detectors agree and each has a clear majority, otherwise
UNCERTAIN, with what each said. Owner's try-out, 2026-10-09: 6 of 6 correct.
Writes OUT_JSON: codes and numbers only, no text.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import sys
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np

# No usage reports, ever (CLAUDE.md, hard rule 7; docs/EGRESS-AUDIT.md): set
# before any library is imported, the same list as scripts/privacy_env.sh.
PRIVACY_ENV = {
    "PYANNOTE_METRICS_ENABLED": "false",
    "OTEL_SDK_DISABLED": "true",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "WANDB_MODE": "disabled",
    "DISABLE_SAFETENSORS_CONVERSION": "true",
}
os.environ.update(PRIVACY_ENV)
os.environ.pop("PYANNOTEAI_API_KEY", None)

# Models load offline once they are on the Mac (language_id sets
# HF_HUB_OFFLINE=1); a model not there yet gives this exit code, or
# "missing_model" in a --serve reply, and language_id fetches it online once.
# The same rule as whisperx_runner.missing_offline (a test keeps them equal).
MISSING_MODEL_EXIT = 7
_MISSING_TYPES = {"LocalEntryNotFoundError", "OfflineModeIsEnabled"}
_MISSING_WORDS = (
    "offline mode",
    "hf_hub_offline",
    "outgoing traffic has been disabled",
    # A download cut off part way (a full disk, a lost network): the
    # folder is there, its model.bin not. One online try fetches the rest
    # (2026-10-29, in the VM's image); offline it would fail every run.
    "unable to open file 'model.bin'",
)


def missing_offline(exc: BaseException | None) -> bool:
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        return False
    seen = 0
    while exc is not None and seen < 20:
        if type(exc).__name__ in _MISSING_TYPES:
            return True
        if any(word in str(exc).lower() for word in _MISSING_WORDS):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


RATE = 16000
UNCERTAIN = "UNCERTAIN"
VOXLINGUA = "speechbrain/lang-id-voxlingua107-ecapa"
WHISPER = "large-v3"
# The GPU's Whisper files: the repository whispermlx resolves "large-v3" to
# (mlx_runner.load), so the language check and transcription share one copy.
MLX_WHISPER = "mlx-community/whisper-large-v3-mlx"


def whisper_backend() -> str:
    """'mlx' (Apple GPU) on an Apple Silicon Mac with MLX, else 'cpu'.
    AUDIO_TO_INSIGHT_LID_WHISPER=mlx|cpu overrides (tests, a comparison)."""
    chosen = os.environ.get("AUDIO_TO_INSIGHT_LID_WHISPER", "").strip().lower()
    if chosen in ("mlx", "cpu"):
        return chosen
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "cpu"
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return "cpu"
    return "mlx"


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{path} must be 16 kHz mono 16-bit PCM")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def sample_starts(audio: np.ndarray, n: int, length: float) -> list[int]:
    """Start samples of n stretches of `length` seconds, spread over the
    recording (10% to 90%), each the loudest stretch within 15 s of its
    point. Fewer when the recording is short."""
    size, total = int(length * RATE), len(audio)
    if total <= size:
        return [0]
    second = RATE
    energy = np.array(
        [
            float((audio[i : i + second] ** 2).mean())
            for i in range(0, total - second + 1, second)
        ]
    )
    starts = []
    for k in range(n):
        centre = int(total * (0.1 + 0.8 * k / max(n - 1, 1)))
        lo = max(0, (centre - 15 * RATE) // second)
        hi = min(len(energy), (centre + 15 * RATE) // second + 1)
        window_seconds = max(int(length), 1)
        best, best_e = lo, -1.0
        for s in range(lo, max(lo + 1, hi - window_seconds + 1)):
            e = float(energy[s : s + window_seconds].mean())
            if e > best_e:
                best, best_e = s, e
        starts.append(min(best * second, total - size))
    return sorted(set(starts))


def majority(answers: list[tuple[str, float]]) -> dict:
    """The most frequent language, its share of samples and mean probability."""
    if not answers:
        return {"language": None, "votes": "0/0", "share": 0.0, "probability": 0.0}
    counts = Counter(lang for lang, _ in answers)
    lang, n = counts.most_common(1)[0]
    probs = [p for language, p in answers if language == lang]
    return {
        "language": lang,
        "votes": f"{n}/{len(answers)}",
        "share": round(n / len(answers), 2),
        "probability": round(float(np.mean(probs)), 3),
        "others": dict(counts),
    }


def verdict(vox: dict, whi: dict) -> str:
    clear = vox["share"] > 0.5 and whi["share"] > 0.5
    if clear and vox["language"] == whi["language"]:
        return vox["language"]
    return UNCERTAIN


@functools.cache
def _voxlingua_model(savedir: Path):
    import logging
    import warnings

    # Two harmless notices, silenced: torchaudio 2.8 (pinned) still has the
    # function SpeechBrain asks about, and the 107 languages are correct.
    warnings.filterwarnings("ignore", message=".*list_audio_backends")
    logging.getLogger("speechbrain.dataio.encoder").setLevel(logging.ERROR)
    from speechbrain.inference.classifiers import EncoderClassifier

    return EncoderClassifier.from_hparams(source=VOXLINGUA, savedir=str(savedir))


@functools.cache
def _whisper_model(backend: str):
    if backend == "mlx":
        # float16 on the GPU, as transcription (whispermlx); the files are
        # the ones mlx_runner loads (HF_HOME), so nothing is downloaded twice.
        import mlx.core as mx
        from mlx_whisper.load_models import load_model

        return load_model(MLX_WHISPER, dtype=mx.float16)
    from faster_whisper import WhisperModel

    # float32 on the CPU, as the pipeline's WhisperX; the model files are the
    # pipeline's own (HF_HOME), so nothing is downloaded twice.
    return WhisperModel(WHISPER, device="cpu", compute_type="float32")


def loaded() -> bool:
    """Are both models already in memory (a --serve worker's later jobs)?"""
    return (
        _voxlingua_model.cache_info().currsize > 0
        and _whisper_model.cache_info().currsize > 0
    )


def _mlx_detect(model, segment: np.ndarray) -> tuple[str, float]:
    """Whisper's language detection on the GPU, as mlx-whisper's own
    transcribe does it: the log-mel of the 30 s stretch, padded to 30 s."""
    import mlx.core as mx
    from mlx_whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.decoding import detect_language

    mel = log_mel_spectrogram(segment, n_mels=model.dims.n_mels)
    mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
    _, probs = detect_language(model, mel)
    lang = max(probs, key=probs.get)
    return lang, float(probs[lang])


def voxlingua(
    audio: np.ndarray, starts: list[int], savedir: Path
) -> list[tuple[str, float]]:
    import torch

    model = _voxlingua_model(savedir)
    size = 10 * RATE
    batch = torch.tensor(np.stack([audio[s : s + size] for s in starts]))
    with torch.no_grad():
        out_prob, _, index, labels = model.classify_batch(batch)
    probs = out_prob.exp()
    return [
        (str(label).split(":")[0].strip(), float(probs[i, index[i]]))
        for i, label in enumerate(labels)
    ]


def whisper(
    audio: np.ndarray, starts: list[int], backend: str | None = None
) -> list[tuple[str, float]]:
    backend = backend or whisper_backend()
    model = _whisper_model(backend)
    size = 30 * RATE
    found = []
    for s in starts:
        segment = audio[s : s + size]
        if backend == "mlx":
            found.append(_mlx_detect(model, segment))
        else:
            lang, prob, _ = model.detect_language(audio=segment)
            found.append((lang, float(prob)))
    return found


PACKAGES = (
    "speechbrain",
    "faster-whisper",
    "ctranslate2",
    "mlx",
    "mlx-whisper",
    "torch",
    "torchaudio",
)
# How Whisper's half ran, for the bench row: rows of the two never pool.
BACKEND_LABEL = {
    "mlx": f"{MLX_WHISPER} float16, Apple GPU (mlx-whisper)",
    "cpu": f"{WHISPER} float32, CPU (faster-whisper)",
}


def versions() -> dict[str, str | None]:
    """What judged the language, for the bench row (codes and numbers)."""
    from importlib import metadata

    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    found["python"] = platform.python_version()
    return found


def detect(audio: np.ndarray, windows: int, savedir: Path) -> dict:
    """Both detectors and the verdict, as one report (codes and numbers)."""
    reused = loaded()
    t = time.monotonic()
    vox = majority(voxlingua(audio, sample_starts(audio, windows, 10), savedir))
    vox_s = round(time.monotonic() - t, 1)
    t = time.monotonic()
    backend = whisper_backend()
    whi = majority(whisper(audio, sample_starts(audio, windows, 30), backend))
    whi_s = round(time.monotonic() - t, 1)
    return {
        "verdict": verdict(vox, whi),
        "voxlingua107": {**vox, "seconds": vox_s},
        "whisper_large_v3": {**whi, "seconds": whi_s, "ran_on": BACKEND_LABEL[backend]},
        "audio_seconds": round(len(audio) / RATE, 1),
        "versions": versions(),
        # Whether this job's seconds include loading the models.
        "models_reused": reused,
    }


REPLY = "REPLY "


def serve(savedir: Path, requests=None, replies=None) -> int:
    """Judge one recording per request line until stdin closes.

    Replies go to the real stdout, prefixed REPLY, one line each; anything a
    library prints goes to stderr instead, so it cannot be read as a reply.
    A failed job is reported and the worker goes on with the next."""
    replies = replies or sys.stdout
    requests = requests or sys.stdin
    sys.stdout = sys.stderr
    for line in requests:
        if not line.strip():
            continue
        try:
            job = json.loads(line)
            audio = read_wav(Path(job["wav"]))
            report = detect(audio, int(job.get("windows") or 5), savedir)
            out = Path(job["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            answer = {"ok": True}
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported, then the next job
            answer = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:240]}
            if missing_offline(exc):
                answer["missing_model"] = True
        replies.write(REPLY + json.dumps(answer) + "\n")
        replies.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lid_runner")
    p.add_argument("wav", type=Path, nargs="?")
    p.add_argument("out_json", type=Path, nargs="?")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--windows", type=int, default=5)
    p.add_argument(
        "--models",
        type=Path,
        default=Path("~/audio-to-insight/system/models").expanduser(),
        help="folder for the VoxLingua107 files (speechbrain/voxlingua107 in it)",
    )
    args = p.parse_args(argv)
    savedir = args.models / "speechbrain" / "voxlingua107"
    if args.serve:
        return serve(savedir)
    if args.wav is None or args.out_json is None:
        p.error("WAV and OUT_JSON are needed (or --serve)")
    audio = read_wav(args.wav)
    report = detect(audio, args.windows, savedir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def run_guarded(argv: list[str] | None = None) -> int:
    try:
        return main(argv)
    except BaseException as exc:
        if missing_offline(exc):
            print(f"MISSING-MODEL {type(exc).__name__}: {exc}"[:400], file=sys.stderr)
            return MISSING_MODEL_EXIT
        raise


if __name__ == "__main__":
    sys.exit(run_guarded())

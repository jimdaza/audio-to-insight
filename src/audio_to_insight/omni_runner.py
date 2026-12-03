"""Transcription with Meta's Omnilingual ASR on the Apple GPU.

Owner's decisions (2026-10-09, docs/design/GPU-ENGINES.md): the languages
the route table sends to Omnilingual (Georgian so far) are transcribed with
omniASR_CTC_1B_v2 on the Apple GPU in bfloat16, the library's default, in
which all the owner's measurements were made. If this fails, transcribe.run
falls back to whispermlx, then to WhisperX on the CPU, and records why.

Run as a subprocess by transcribe.run, in its own pinned environment
(~/audio-to-insight/system/venv-omnilingual, requirements/omnilingual.lock.txt),
never imported by the pipeline's environment. Standalone on purpose (`python
-I`): besides the standard library and numpy, it imports only
whisperx_runner.py from its own folder, for the checkpoint format.

    python -I omni_runner.py AUDIO OUT_DIR --language ka [--model
        omniASR_CTC_1B_v2] [--precision bfloat16] [--resume]

Exactly what the owner's try-out measured (lab/asr_trial/trial.py):
the audio as 16 kHz mono, cut into pieces of about 20 s at the quietest
moment (split_points; a test checks it cuts as the try-out does, always under
the model's 40 s limit), each piece a WAV file, transcribed eight at a time
with batch_size 2. CTC models take no language and detect none: --language
is the language that language ID agreed on, written into the result for the
word alignment model and the DOCX.

It does stage 1 only and leaves the transcription checkpoint, one segment per
piece (start, end, text), marked as just made (`_engine.fresh`), in the
format whisperx_runner.py reads; whisperx_runner --engine omnilingual then
does word alignment (WhisperX's wav2vec2 model for the language, as for
Whisper), diarization and the output files, so the DOCX is made as for any
other engine. With --resume, a checkpoint from an earlier attempt with the
same audio and settings is kept and nothing is transcribed.

Transcribed segments are printed as "Transcript: ..." lines, which
transcribe.py shows only in an interactive terminal and never logs.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
import time
import wave
from importlib import metadata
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import whisperx_runner as wr  # the checkpoint format; stdlib only

ENGINE = "omnilingual"
MODEL = "omniASR_CTC_1B_v2"
PRECISIONS = ("bfloat16", "float32")
PACKAGES = ("omnilingual-asr", "fairseq2", "fairseq2n", "torch", "torchaudio")
RATE = 16000
STEP = 8  # pieces per call, as in the try-out
BATCH = 2  # pieces per forward pass, as in the try-out


def versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    # The interpreter too: environments built weeks apart can differ in it.
    found["python"] = platform.python_version()
    return found


def to_wav(audio: str, wav: Path) -> None:
    """A 16 kHz mono 16-bit copy, as the try-out's shell script made it."""
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            audio,
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav),
        ],
        check=True,
    )


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{path} must be 16 kHz mono 16-bit PCM")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def split_points(
    audio: np.ndarray, target: float = 20.0, search: float = 5.0
) -> list[tuple[int, int]]:
    """(start, end) sample ranges of about `target` seconds, each cut at the
    quietest 50 ms within `search` seconds before the target. Never longer
    than target + 0 s, so always under 40 s. The try-out's own function
    (trial.py); tests/test_omnilingual.py checks that both cut the same."""
    frame = int(0.05 * RATE)
    n = len(audio)
    pieces, start = [], 0
    while n - start > target * RATE:
        lo = start + int((target - search) * RATE)
        hi = start + int(target * RATE)
        window = audio[lo:hi]
        frames = len(window) // frame
        energy = (window[: frames * frame].reshape(frames, frame) ** 2).mean(axis=1)
        cut = lo + int(np.argmin(energy)) * frame + frame // 2
        pieces.append((start, cut))
        start = cut
    if n - start > 0:
        pieces.append((start, n))
    return pieces


def _text(item) -> str:
    """The pipeline returns strings; tolerate (best, all) pairs and objects
    with .text, as the try-out did."""
    if isinstance(item, tuple):
        item = item[0]
    if isinstance(item, list):
        item = item[0] if item else ""
    return str(getattr(item, "text", item) or "").strip()


def _gpu_mb(torch) -> float | None:
    """Memory the Metal driver holds for this process at the end (the GPU
    memory that RSS misses). torch has no peak counter for the Apple GPU, so
    this is a lower bound of the peak."""
    try:
        return round(torch.mps.driver_allocated_memory() / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001 - a measurement must never fail a run
        return None


def transcribe(paths: list[Path], model_id: str, precision: str, device: str):
    """One text per piece, exactly as the try-out's run_omnilingual."""
    import torch
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[precision]
    # The library's default dtype is bfloat16; passed explicitly, so a change
    # of default in a later release cannot change it silently.
    pipeline = ASRInferencePipeline(model_card=model_id, device=device, dtype=dtype)
    files = [str(p) for p in paths]
    out: list[str] = []
    for i in range(0, len(files), STEP):
        batch = files[i : i + STEP]
        # CTC models take no language: they write what they hear.
        out += [_text(x) for x in pipeline.transcribe(batch, batch_size=BATCH)]
        done = min(i + STEP, len(files))
        print(f"Progress: {done * 100 / len(files):.2f}%...", flush=True)
    return out, torch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="omni_runner")
    p.add_argument("audio")
    p.add_argument("out_dir")
    p.add_argument("--language", required=True, help="from language ID")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--precision", choices=PRECISIONS, default="bfloat16")
    p.add_argument("--device", default="mps")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--pcm",
        default=None,
        help="the 16 kHz mono copy (the same ffmpeg conversion as to_wav)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = wr.checkpoint_key(
        args.audio,
        args.model,
        args.precision,
        args.language,
        wr.DEFAULT_CHUNK_SIZE,
        ENGINE,
    )
    asr_path = out_dir / wr.ASR_CHECKPOINT
    if args.resume and wr._load_checkpoint(asr_path, key, "transcription"):
        print("Reusing the Omnilingual transcription of an earlier attempt", flush=True)
        return 0

    # Operations the Apple GPU backend lacks run on the CPU instead of
    # failing, as in the try-out.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    wr.stage("transcription")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".omni-") as tmp:
        wav = Path(args.pcm) if args.pcm else Path(tmp) / "audio.wav"
        if not args.pcm:
            to_wav(args.audio, wav)
        audio = read_wav(wav)
        pieces = split_points(audio)
        paths = []
        for i, (a, b) in enumerate(pieces):
            path = Path(tmp) / f"piece{i:04d}.wav"
            write_wav(path, audio[a:b])
            paths.append(path)
        print(
            f"omnilingual: {args.model}, {args.precision}, on {args.device}, "
            f"{len(audio) / RATE / 60:.1f} min in {len(pieces)} pieces",
            flush=True,
        )
        texts, torch = transcribe(paths, args.model, args.precision, args.device)
    if len(texts) != len(pieces):
        raise SystemExit(
            f"omnilingual returned {len(texts)} texts for {len(pieces)} pieces"
        )
    segments = [
        {"start": round(a / RATE, 3), "end": round(b / RATE, 3), "text": text}
        for (a, b), text in zip(pieces, texts)
        if text
    ]
    for s in segments:
        # Shown only in an interactive terminal (transcribe.py), never logged.
        print(f"Transcript: [{s['start']} --> {s['end']}] {s['text']}", flush=True)
    report = {
        "engine": ENGINE,
        "model_repo": args.model,
        "precision": args.precision,
        "device": args.device,
        "decoding": "greedy (CTC)",
        "seconds": round(time.monotonic() - started, 1),
        "peak_rss_mb": wr.peak_rss_mb(),
        "gpu_peak_mb": _gpu_mb(torch) if args.device == "mps" else None,
        "versions": versions(),
        "pieces": len(pieces),
        # No 448-token limit: CTC writes what it hears, nothing is cut off.
        "asr_counts": {"segments": len(segments), "cut_off": 0},
        "fresh": True,
    }
    wr._save_checkpoint(
        asr_path,
        key,
        {"segments": segments, "language": args.language, "_engine": report},
    )
    return 0


if __name__ == "__main__":
    sys.exit(wr.run_guarded(main))

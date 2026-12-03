"""Transcription on the Apple GPU: whispermlx (Whisper large-v3 through MLX).

Owner's decision (2026-10-09, docs/design/GPU-ENGINES.md): Whisper on the
Mac runs on the GPU through whispermlx in float16, the precision the owner
benchmarked (2.6x faster than WhisperX on the CPU, the same errors on the
Spanish test). If this fails, transcribe.run falls back to WhisperX on the
CPU in float32 and records why.

Run as a subprocess by transcribe.run, in its own pinned environment
(~/audio-to-insight/system/venv-whispermlx, requirements/whispermlx.lock.txt),
never imported by the pipeline's environment. Standalone on purpose (`python
-I`): it imports whisperx_runner.py from its own folder only for the
checkpoint format, which has no imports beyond the standard library.

    python -I mlx_runner.py AUDIO OUT_DIR [--model large-v3] [--precision
        float16] [--language xx] [--chunk-size 30] [--resume]

It does stage 1 only (voice detection + Whisper) and leaves the
transcription checkpoint, marked as just made (`_engine.fresh`), in the
format whisperx_runner.py reads; whisperx_runner --engine whispermlx then
does word alignment, diarization and the output files as before. With
--resume, a checkpoint from an earlier attempt with the same audio and
settings is kept and nothing is transcribed.

How the model is loaded is the owner's try-out code (lab/asr_trial/
trial.py, run_whispermlx): whispermlx ignores compute_type, so the model is
loaded here in the chosen precision, every floating-point weight is checked,
and each chunk is decoded in it. Decoding is greedy with Whisper's
temperature fallback (mlx-whisper has no beam search). Voice detection runs
on the CPU, as in whisperx.

Transcribed segments are printed as "Transcript: ..." lines, which
transcribe.py shows only in an interactive terminal and never logs.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

import whisperx_runner as wr  # the checkpoint format; stdlib only

ENGINE = "whispermlx"
PRECISIONS = ("float16", "float32")
PACKAGES = ("whispermlx", "mlx-whisper", "mlx", "mlx-metal")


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


def _quiet() -> None:
    """The same harmless noise the pipeline collapses (transcribe.py):
    torchcodec is not needed (the audio is passed in memory), and Lightning
    upgrades the bundled voice-detection checkpoint in memory only."""
    import importlib
    import logging
    import warnings

    warnings.filterwarnings("ignore", message=r"\s*torchcodec is not installed")
    for package in ("lightning.pytorch", "pytorch_lightning"):
        try:
            importlib.import_module(package)
        except ImportError:
            pass
    for name in list(logging.root.manager.loggerDict):
        if name.startswith(("lightning", "pytorch_lightning")):
            logging.getLogger(name).setLevel(logging.WARNING)


def _gpu_peak_mb(mx) -> float | None:
    """MLX's own peak of GPU memory, which the process's RSS misses. Newer
    MLX has mx.get_peak_memory, older mx.metal.get_peak_memory."""
    get = getattr(mx, "get_peak_memory", None) or getattr(
        getattr(mx, "metal", None), "get_peak_memory", None
    )
    try:
        return round(get() / (1024 * 1024), 1) if get else None
    except Exception:  # noqa: BLE001 - a measurement must never fail a run
        return None


def _token_counter(model):
    """Whisper's own tokenizer, to count segments stopped at its 448-token
    limit, as whisperx_runner does. None if it cannot be built."""
    try:
        from mlx_whisper.tokenizer import get_tokenizer

        tokenizer = get_tokenizer(True, num_languages=model.num_languages)
    except Exception:  # noqa: BLE001 - counting must never fail a run
        return None
    return lambda text: len(tokenizer.encode(text))


def load(model_name: str, precision: str):
    """The Whisper model in `precision`, every floating-point weight checked,
    installed where mlx-whisper looks for it. Returns (mx, model, repo)."""
    import mlx.core as mx
    import mlx_whisper
    from mlx.utils import tree_flatten, tree_map
    from mlx_whisper.load_models import load_model
    from mlx_whisper.transcribe import ModelHolder
    from whispermlx.asr import _resolve_mlx_model

    fp16 = precision == "float16"
    want = mx.float16 if fp16 else mx.float32
    repo = _resolve_mlx_model(model_name)
    model = load_model(repo, dtype=want)
    floating = (mx.float16, mx.bfloat16, mx.float32)
    model.update(
        tree_map(
            lambda x: x.astype(want) if x.dtype in floating else x,
            model.parameters(),
        )
    )
    # Every floating-point weight in the chosen precision (integer tables,
    # such as the alignment heads, stay as they are).
    left = sorted(
        name
        for name, v in tree_flatten(model.parameters())
        if v.dtype in floating and v.dtype != want
    )
    if left:
        raise SystemExit(f"whispermlx: not {precision}: {', '.join(left[:5])}")
    # mlx-whisper keeps one model in memory; whispermlx calls it per chunk.
    ModelHolder.model, ModelHolder.model_path = model, repo
    plain = mlx_whisper.transcribe
    mlx_whisper.transcribe = lambda *a, **k: plain(*a, **{**k, "fp16": fp16})
    return mx, model, repo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="mlx_runner")
    p.add_argument("audio")
    p.add_argument("out_dir")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--precision", choices=PRECISIONS, default="float16")
    p.add_argument("--language", default=None)
    p.add_argument("--chunk-size", type=int, default=wr.DEFAULT_CHUNK_SIZE)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pcm", default=None, help="16 kHz mono copy to read instead")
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
        args.chunk_size,
        ENGINE,
    )
    asr_path = out_dir / wr.ASR_CHECKPOINT
    if args.resume and wr._load_checkpoint(asr_path, key, "transcription"):
        print("Reusing the GPU transcription of an earlier attempt", flush=True)
        return 0

    wr.stage("transcription")
    started = time.monotonic()
    _quiet()
    mx, model, repo = load(args.model, args.precision)
    import whispermlx
    from whispermlx.audio import load_audio

    device = "mps" if "gpu" in str(mx.default_device()).lower() else "cpu"
    print(f"whispermlx: {repo}, {args.precision}, on {device}", flush=True)
    pipeline = whispermlx.load_model(
        args.model,
        device="cpu",  # voice detection; Whisper itself runs on the GPU
        language=args.language,
        vad_options={"chunk_size": args.chunk_size},
    )
    result = pipeline.transcribe(
        load_audio(args.pcm or args.audio),
        language=args.language,
        chunk_size=args.chunk_size,
        print_progress=True,
    )
    segments = [
        {"start": s["start"], "end": s["end"], "text": s.get("text") or ""}
        for s in result.get("segments") or []
    ]
    for s in segments:
        # Shown only in an interactive terminal (transcribe.py), never logged.
        print(f"Transcript: [{s['start']} --> {s['end']}] {s['text']}", flush=True)
    seconds = round(time.monotonic() - started, 1)
    report = {
        "engine": ENGINE,
        "model_repo": repo,
        "precision": args.precision,
        "device": device,
        "decoding": "greedy",
        "seconds": seconds,
        "peak_rss_mb": wr.peak_rss_mb(),
        "gpu_peak_mb": _gpu_peak_mb(mx),
        "versions": versions(),
        "asr_counts": {
            "segments": len(segments),
            "cut_off": wr.count_cut_off(segments, _token_counter(model)),
        },
        "fresh": True,
    }
    wr._save_checkpoint(
        asr_path,
        key,
        {"segments": segments, "language": result.get("language"), "_engine": report},
    )
    return 0


if __name__ == "__main__":
    sys.exit(wr.run_guarded(main))

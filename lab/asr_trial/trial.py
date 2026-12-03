"""Transcribe one audio excerpt with one candidate speech engine.

A try-out, outside the pipeline (owner's test, 2026-10-09): which engine
transcribes Georgian and Arabic interviews best? Run by lab/asr_trial.sh
in that engine's own throwaway environment; never imported by the pipeline.

    python trial.py ENGINE WAV OUT_DIR --language ka [--offset SECONDS]

ENGINE: fastconformer (Georgian, NVIDIA NeMo), omnilingual (Meta, any
language), cohere (Arabic, Cohere Transcribe Arabic), whisperx (the
pipeline's own, on the CPU), whispermlx (the same Whisper on the Apple GPU,
through MLX, in float32).

WAV must be 16 kHz mono 16-bit PCM (the shell script makes it with ffmpeg).
The audio is cut into pieces of about 20 s at the quietest moment nearby,
the same way for every engine, so the comparison is fair and each piece
stays under Omnilingual's 40 s limit. Output, in OUT_DIR:

  <stem>.<engine>.txt   "[HH:MM:SS - HH:MM:SS] text" per piece, the layout
                        `make score` reads (times include --offset)
  <stem>.<engine>.json  engine, model, versions, device, timings, memory

Everything runs on this computer. Models are downloaded once, into the
folder the shell script sets (HF_HOME, XDG_CACHE_HOME).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
import time
import wave
from importlib import metadata
from pathlib import Path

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

import numpy as np

RATE = 16000

MODELS = {
    "fastconformer": "nvidia/stt_ka_fastconformer_hybrid_large_pc",
    # The 1B (3.7 GB) scored best on the Georgian test and runs fast on the
    # Apple GPU; TRIAL_MODEL=omniASR_CTC_300M_v2 (1.3 GB) for the small one.
    "omnilingual": "omniASR_CTC_1B_v2",
    "cohere": "CohereLabs/cohere-transcribe-arabic-07-2026",
    # The pipeline's own engine and settings (float32, auto-detected
    # language), run in the pipeline's environment: the baseline.
    "whisperx": "large-v3",
    # The same Whisper on the Apple GPU (MLX), float32 by default here (TRIAL_PRECISION=float16 as the pipeline).
    "whispermlx": "large-v3",
}
# Omnilingual names languages with ISO 639-3 plus script.
OMNI_LANGS = {"ka": "kat_Geor", "ar": "arb_Arab", "ru": "rus_Cyrl", "de": "deu_Latn"}
PACKAGES = {
    "fastconformer": ("nemo_toolkit", "torch"),
    "omnilingual": ("omnilingual-asr", "fairseq2", "torch"),
    "cohere": ("transformers", "torch"),
    "whisperx": ("whisperx", "faster-whisper", "ctranslate2", "torch"),
    "whispermlx": ("whispermlx", "mlx-whisper", "mlx", "torch"),
}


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
    than target + 0 s, so always under 40 s."""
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


def stamp(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def versions(engine: str) -> dict[str, str | None]:
    found = {}
    for name in PACKAGES[engine]:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


_LOADED: list[float] = []
# whispermlx only: "float32" (the pipeline's precision, default) or
# "float16" (to measure what float32 costs in speed and gains in accuracy).
PRECISION = ["float32"]


def loaded() -> None:
    """Called by each engine once its model is in memory: the time before
    is loading (and, the first time, downloading), the time after is
    transcribing."""
    _LOADED.append(time.monotonic())


def _text(item) -> str:
    """NeMo returns strings, Hypothesis objects, or (best, all) pairs."""
    if isinstance(item, tuple):
        item = item[0]
    if isinstance(item, list):
        item = item[0] if item else ""
    return str(getattr(item, "text", item) or "").strip()


# -- engines: each takes piece files (and arrays) and returns their texts ----


def run_fastconformer(paths, arrays, language, device, model_id):
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.from_pretrained(model_id, map_location=device)
    model.eval()
    loaded()
    out = model.transcribe([str(p) for p in paths], batch_size=4)
    if isinstance(out, tuple):  # older NeMo: (best, all)
        out = out[0]
    return [_text(x) for x in out]


def run_omnilingual(paths, arrays, language, device, model_id):
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    # Downloaded once into FAIRSEQ2_CACHE_DIR (the pipeline's models/fairseq2,
    # set by asr_trial.sh); later runs only load it from disk. The download
    # itself shows no progress.
    cache = Path(
        os.environ.get("FAIRSEQ2_CACHE_DIR")
        or Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "fairseq2"
    ).expanduser()
    # Files are named like the model, with dashes: omniASR-CTC-300M-v2.pt
    wanted = model_id.replace("_", "-").lower()
    first = not (
        cache.exists() and any(wanted in f.name.lower() for f in cache.rglob("*.pt"))
    )
    print(
        f"Loading {model_id}"
        + (" (first time: downloading it, no progress shown)..." if first else "..."),
        flush=True,
    )
    # Its own default is CUDA or else the CPU; the device is passed explicitly.
    pipeline = ASRInferencePipeline(model_card=model_id, device=device)
    loaded()
    files = [str(p) for p in paths]
    lang = OMNI_LANGS.get(language, language)
    out = []
    step = 8
    for i in range(0, len(files), step):
        batch = files[i : i + step]
        if "_CTC_" in model_id:
            # CTC models take no language: they write what they hear.
            out += pipeline.transcribe(batch, batch_size=2)
        else:
            out += pipeline.transcribe(batch, lang=[lang] * len(batch), batch_size=2)
        print(f"  {min(i + step, len(files))}/{len(files)} pieces", flush=True)
    return [_text(x) for x in out]


def run_cohere(paths, arrays, language, device, model_id):
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    token = os.environ.get("HF_TOKEN") or None
    processor = AutoProcessor.from_pretrained(model_id, token=token)
    model = CohereAsrForConditionalGeneration.from_pretrained(
        model_id, token=token, torch_dtype=torch.float32
    ).to(device)
    model.eval()
    loaded()
    texts = []
    for audio in arrays:
        inputs = processor(
            audio, sampling_rate=RATE, return_tensors="pt", language=language
        )
        inputs = inputs.to(device, dtype=model.dtype)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=448)
        decoded = processor.decode(ids, skip_special_tokens=True)
        texts.append(_text(decoded))
    return texts


def _quiet_whisperx() -> None:
    """The same harmless noise the pipeline collapses (transcribe.py):
    torchcodec is not needed (the audio is passed in memory), and Lightning
    upgrades the bundled voice-detection checkpoint in memory only. Call
    before importing whisperx or whispermlx."""
    import logging
    import warnings

    warnings.filterwarnings("ignore", message=r"\s*torchcodec is not installed")
    import importlib

    for package in ("lightning.pytorch", "pytorch_lightning"):
        try:
            importlib.import_module(package)
        except ImportError:
            pass

    # After the imports: Lightning sets its own loggers to INFO when imported.
    for name in list(logging.root.manager.loggerDict):
        if name.startswith(("lightning", "pytorch_lightning")):
            logging.getLogger(name).setLevel(logging.WARNING)


def _segments(result: dict) -> list[tuple[float, float, str]]:
    return [
        (s["start"], s["end"], (s.get("text") or "").strip())
        for s in result["segments"]
    ]


def run_whisperx(paths, arrays, language, device, model_id):
    """As the pipeline transcribes: the whole excerpt at once, whisperx's own
    voice detection and 30 s chunks, language detected. Returns its own
    segments (start, end, text) instead of one text per piece. CTranslate2
    has no Apple GPU backend, so this always runs on the CPU."""
    _quiet_whisperx()
    import whisperx

    model = whisperx.load_model(model_id, device="cpu", compute_type="float32")
    loaded()
    result = model.transcribe(np.concatenate(arrays), batch_size=8)
    return _segments(result)


def run_whispermlx(paths, arrays, language, device, model_id):
    """whisperx's way (voice detection, 30 s chunks, language detected) with
    Whisper on the Apple GPU through MLX. Float32, as the pipeline: the
    published MLX weights are float16 and whispermlx ignores compute_type,
    so the model is loaded here, cast to float32 and checked, and every
    chunk is computed in float32 (fp16=False). Voice detection stays on the
    CPU, as in the pipeline."""
    _quiet_whisperx()
    import mlx.core as mx
    import mlx_whisper
    import whispermlx
    from mlx.utils import tree_flatten, tree_map
    from mlx_whisper.load_models import load_model
    from mlx_whisper.transcribe import ModelHolder
    from whispermlx.asr import _resolve_mlx_model

    if device == "cpu":  # the fallback after a GPU failure
        mx.set_default_device(mx.cpu)
    fp16 = PRECISION[0] == "float16"
    want = mx.float16 if fp16 else mx.float32
    repo = _resolve_mlx_model(model_id)
    whisper_model = load_model(repo, dtype=want)
    floating = (mx.float16, mx.bfloat16, mx.float32)
    whisper_model.update(
        tree_map(
            lambda x: x.astype(want) if x.dtype in floating else x,
            whisper_model.parameters(),
        )
    )
    # Every floating-point weight in the chosen precision (integer tables,
    # such as the alignment heads, stay as they are).
    left = sorted(
        name
        for name, v in tree_flatten(whisper_model.parameters())
        if v.dtype in floating and v.dtype != want
    )
    if left:
        raise SystemExit(f"whispermlx: not {PRECISION[0]}: {', '.join(left[:5])}")
    # mlx-whisper keeps one model in memory; whispermlx calls it per chunk.
    ModelHolder.model, ModelHolder.model_path = whisper_model, repo
    plain = mlx_whisper.transcribe
    mlx_whisper.transcribe = lambda *a, **k: plain(*a, **{**k, "fp16": fp16})
    try:
        model = whispermlx.load_model(model_id, device="cpu")
        loaded()
        print(f"  weights {PRECISION[0]}, on {mx.default_device()}", flush=True)
        result = model.transcribe(np.concatenate(arrays))
    finally:
        mlx_whisper.transcribe = plain
    return _segments(result)


# Engines that return their own segments (start, end, text), not one text
# per piece.
OWN_SEGMENTS = {"whisperx", "whispermlx"}

ENGINES = {
    "whisperx": run_whisperx,
    "whispermlx": run_whispermlx,
    "fastconformer": run_fastconformer,
    "omnilingual": run_omnilingual,
    "cohere": run_cohere,
}


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001, S110 - no torch or no GPU: the CPU it is
        pass
    return "cpu"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trial")
    p.add_argument("engine", choices=sorted(ENGINES))
    p.add_argument("wav", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--language", required=True, help="ka, ar, ...")
    p.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="where the excerpt starts in the recording, seconds",
    )
    p.add_argument("--model", default=None, help="override the default model")
    p.add_argument(
        "--device",
        default="auto",
        help="auto (Apple GPU if usable, else CPU; CPU fallback on any GPU error), mps or cpu",
    )
    p.add_argument("--stem", default=None, help="output name, default: wav name")
    p.add_argument(
        "--tag", default=None, help="added to the output name (test environment)"
    )
    p.add_argument(
        "--precision",
        choices=("float32", "float16"),
        default="float32",
        help="whispermlx only; the pipeline runs it in float16 (mlx_runner.py)",
    )
    args = p.parse_args(argv)
    if args.precision != "float32" and args.engine != "whispermlx":
        raise SystemExit("--precision applies to whispermlx only")
    PRECISION[0] = args.precision

    model_id = args.model or MODELS[args.engine]
    # Same rule as the pipeline's diarization: the Apple GPU when there is
    # one, the CPU otherwise and as the fallback below.
    device = "cpu" if args.engine == "whisperx" else pick_device(args.device)
    audio = read_wav(args.wav)
    pieces = split_points(audio)
    arrays = [audio[a:b] for a, b in pieces]
    stem = args.stem or args.wav.stem
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"{args.engine}: {model_id} on {device}, {len(audio) / RATE / 60:.1f} min "
        f"in {len(pieces)} pieces",
        flush=True,
    )
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, piece in enumerate(arrays):
            path = Path(tmp) / f"piece{i:04d}.wav"
            write_wav(path, piece)
            paths.append(path)
        fallback = None
        try:
            texts = ENGINES[args.engine](paths, arrays, args.language, device, model_id)
        except Exception as exc:  # any GPU failure: try the CPU
            if device == "cpu":
                raise
            fallback = f"{device} failed ({type(exc).__name__}: {exc}); used the CPU"
            print(f"  {fallback}", flush=True)
            device = "cpu"
            started = time.monotonic()  # time the run that produced the text
            texts = ENGINES[args.engine](paths, arrays, args.language, device, model_id)
    finished = time.monotonic()
    wall = round(finished - started, 1)
    # The last mark belongs to the run that produced the text.
    load = round(_LOADED[-1] - started, 1) if _LOADED else None
    work = round(finished - _LOADED[-1], 1) if _LOADED else wall
    if args.engine in OWN_SEGMENTS:  # (start, end, text); none for silence
        spans = [(a, b) for a, b, _ in texts]
        texts = [t for _, _, t in texts]
    elif len(texts) == len(pieces):
        spans = [(a / RATE, b / RATE) for a, b in pieces]
    else:
        raise SystemExit(
            f"{args.engine} returned {len(texts)} texts for {len(pieces)} pieces"
        )

    lines = [
        f"[{stamp(args.offset + a)} - {stamp(args.offset + b)}] {t}"
        for (a, b), t in zip(spans, texts)
    ]
    # Another model than the engine's default gets its own file name, so
    # results of different models never overwrite each other.
    # Omnilingual comes in several sizes, so its file names always carry the
    # model; another engine's only when a non-default model was asked for.
    model_part = model_id if args.engine == "omnilingual" else args.model
    precision = args.precision if args.precision != "float32" else None
    label = "-".join(x for x in (args.engine, model_part, precision, args.tag) if x)
    txt = args.out_dir / f"{stem}.{label}.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    audio_seconds = round(len(audio) / RATE, 1)
    meta = {
        "recording": stem,
        "environment": args.tag or "own",
        "engine": args.engine,
        "model": model_id,
        "precision": args.precision if args.engine == "whispermlx" else None,
        "language": args.language,
        "device": device,
        "device_fallback": fallback,
        "versions": versions(args.engine),
        "audio_seconds": audio_seconds,
        "wall_seconds": wall,
        "real_time_factor": round(wall / audio_seconds, 3) if audio_seconds else None,
        # Loading the model (first time: downloading it) versus transcribing:
        # the transcribing time is the fair speed figure across engines.
        "load_seconds": load,
        "transcribe_seconds": work,
        "transcribe_real_time_factor": (
            round(work / audio_seconds, 3) if audio_seconds else None
        ),
        "pieces": len(pieces),
        "peak_rss_mb": peak_rss_mb(),
        "offset_seconds": args.offset,
    }
    (args.out_dir / f"{stem}.{label}.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(
        f"Done in {wall / 60:.1f} min: loading {load if load is not None else '?'} s, "
        f"transcribing {work / 60:.1f} min (real-time factor "
        f"{meta['transcribe_real_time_factor']}), peak memory {meta['peak_rss_mb']} MB.\n"
        f"Wrote {txt}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run whisperx in stages, with a checkpoint after each one.

Run as a subprocess by transcribe.run(), never imported by the orchestrator:
a process that dies (out of memory, a crash in a native library) cannot take
the pipeline down with it.

    python -m audio_to_insight.whisperx_runner AUDIO OUT_DIR [options]

The stages are the ones whisperx's own command line runs, with its defaults:

  1. transcription (VAD + Whisper)   -> checkpoint OUT_DIR/.stage-asr.json
  2. word alignment (wav2vec2)       -> checkpoint OUT_DIR/.stage-align.json
  3. speaker diarization (pyannote)
  4. output files (json, srt, txt, vtt, tsv), as the whisperx CLI writes them

Why stages: whisperx's CLI runs all of them in one go, so a failure in
alignment or diarization lost the transcription, and every fallback started
again from scratch (up to three full transcriptions of one file). Here a
failing alignment or diarization is skipped and recorded, and the transcript
is kept. With --resume (the pipeline always passes it), checkpoints left by
an earlier attempt are reused instead of transcribing again: after the
process was killed in a later stage, after a failed attempt, or after a run
that was stopped (Ctrl+C, the Mac shut down). A checkpoint counts only for
the same audio bytes (size and SHA-1) and the same model settings.

Cut-off segments: Whisper writes at most 448 tokens of text per audio chunk
(faster-whisper's max_length). In scripts its tokenizer handles poorly
(Georgian, for one) a 30 s chunk needs more, so the text of each chunk stops
part way, often inside a letter (a broken character at the end). Nothing
can recover that text afterwards. The runner counts such segments right after
transcription (`cut_off_segments` in .stages.json), and `--chunk-size` sets a
shorter chunk (whisperx's default is 30 s) so each chunk fits the limit.

The GPU engines (--engine whispermlx, --engine omnilingual): mlx_runner.py
or omni_runner.py, each in its own environment, does stage 1 and leaves the
transcription checkpoint, marked as just made (`_engine.fresh`); this runner
then does stages 2 to 4 from it and never transcribes itself. Its time, memory and versions go into the stage
report like a transcription made here.

Also fixed on the way: the CLI writes "language": "en" into the JSON for
every file whose language it detected itself. The detected language is
written here, so the DOCX header and its right-to-left layout are correct.

Writes OUT_DIR/.stages.json: per-stage seconds, what was applied and why not,
peak memory, and the exact package versions (thesis data).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import sys
import time
from importlib import metadata
from pathlib import Path

# No usage reports, ever (CLAUDE.md, hard rule 7; docs/EGRESS-AUDIT.md): set
# before any library is imported, the same list as scripts/privacy_env.sh.
# pyannote.audio 4 otherwise reports model loads, audio length and speaker
# counts to otel.pyannote.ai (found 2026-10-26).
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

ASR_CHECKPOINT = ".stage-asr.json"
ALIGN_CHECKPOINT = ".stage-align.json"
STAGES_FILE = ".stages.json"

# Whisper's text limit per chunk: faster-whisper generates at most 448 tokens,
# a few of them the prompt. A segment re-encoded to this many tokens or more
# was almost certainly stopped by the limit.
CUT_OFF_TOKENS = 430
DEFAULT_CHUNK_SIZE = 30  # whisperx's own default, in seconds

PACKAGES = (
    "whisperx",
    "faster-whisper",
    "ctranslate2",
    "pyannote.audio",
    "torch",
    "torchaudio",
)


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


def merged_versions(engine_versions: dict | None, engine: str) -> dict:
    """This environment's versions plus the GPU engine's. A package both
    have (torch, torchaudio) keeps this environment's name and value; the
    engine's own is named "<engine> <package>", so the row never claims the
    wrong torch for alignment and diarization."""
    merged = versions()
    for name, version in (engine_versions or {}).items():
        merged[f"{engine} {name}" if name in merged else name] = version
    return merged


def peak_rss_mb() -> float:
    """Peak resident memory of this process. macOS reports bytes, Linux KiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(peak / divisor, 1)


def stage(name: str) -> None:
    print(f"STAGE {name}", flush=True)


def fingerprint(audio: str) -> str | None:
    """Size and SHA-1 of the audio file: a checkpoint is reused only for
    exactly the same bytes."""
    try:
        digest = hashlib.sha1()
        with open(audio, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return f"{Path(audio).stat().st_size}:{digest.hexdigest()}"
    except OSError:
        return None


# Models load offline once they are on the Mac (transcribe._invoke sets
# HF_HUB_OFFLINE=1): no request to Hugging Face, not even a check for a newer
# version. A model that is not there yet makes the runner exit with this
# code, and the pipeline runs the same step once more online to fetch it
# (owner, 2026-10-26: new models yes, any other data no).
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
    """Did this fail only because a model is not on the Mac and downloads
    were off? Looks through the whole chain of causes."""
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


class CloudPipelineRefused(RuntimeError):
    pass


def refuse_cloud_pipeline(model) -> None:
    """pyannote builds whatever pipeline class a model's config.yaml names,
    and hands it the token. Its paid pyannoteAI pipelines send the audio to
    api.pyannote.ai; a model from Hugging Face's default branch could switch
    to one. Refused before any audio reaches it (hard rule 1)."""
    module = type(model).__module__ or ""
    if "pyannoteai" in module.lower():
        raise CloudPipelineRefused(
            f"refused: {type(model).__name__} ({module}) is pyannote's cloud "
            "service; audio never leaves the Mac"
        )


def is_cut_off(text: str, count_tokens=None) -> bool:
    """Did the token limit stop this segment's text? A broken character
    (U+FFFD) at the end is the sure sign; a token count at the limit is the
    other one, when a tokenizer is at hand."""
    stripped = text.rstrip()
    if stripped.endswith("\ufffd"):
        return True
    if count_tokens is None or not stripped:
        return False
    try:
        return count_tokens(stripped) >= CUT_OFF_TOKENS
    except Exception:  # noqa: BLE001 - a counting problem must not fail a run
        return False


def _token_counter(model):
    """Count Whisper tokens with the model's own byte-pair tokenizer, as
    faster-whisper's Tokenizer.encode does. whisperx drops its language
    tokenizer after an auto-detected transcription, so the underlying one is
    used; the language does not change how text is split. None if absent."""
    try:
        hf = model.model.hf_tokenizer
    except AttributeError:
        return None
    return lambda text: len(hf.encode(text, add_special_tokens=False).ids)


def count_cut_off(segments: list[dict], count_tokens=None) -> int:
    return sum(1 for s in segments if is_cut_off(s.get("text") or "", count_tokens))


ENGINES = ("whisperx", "whispermlx", "omnilingual")


def checkpoint_key(
    audio: str,
    model: str,
    compute_type: str,
    language: str | None,
    chunk_size: int,
    engine: str = "whisperx",
) -> dict:
    """What a transcription checkpoint was made from. Shared with
    mlx_runner.py, so both write and read the same key."""
    key = {
        "audio": fingerprint(audio),
        "model": model,
        "compute_type": compute_type,
        "language": language,
    }
    # Only a non-default chunk length, and only an engine other than
    # WhisperX, enter the key, so checkpoints saved before these settings
    # existed stay valid.
    if chunk_size != DEFAULT_CHUNK_SIZE:
        key["chunk_size"] = chunk_size
    if engine != "whisperx":
        key["engine"] = engine
    return key


def _save_checkpoint(path: Path, key: dict, result: dict) -> None:
    _save(path, {"key": key, "result": result})


def _load_checkpoint(path: Path, key: dict, what: str) -> dict | None:
    """The saved result, if it was made from the same audio and settings."""
    data = _load(path)
    if not data:
        return None
    if not key.get("audio") or data.get("key") != key:
        print(
            f"Ignoring the saved {what}: it was made from different audio or settings",
            flush=True,
        )
        return None
    return data.get("result")


def _save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="whisperx_runner")
    p.add_argument("audio")
    p.add_argument("out_dir")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--compute-type", default="float32")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--language", default=None)
    p.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="seconds of audio per Whisper chunk (whisperx default 30); "
        "shorter keeps each chunk under Whisper's text limit",
    )
    p.add_argument(
        "--engine",
        choices=ENGINES,
        default="whisperx",
        help="whispermlx or omnilingual: the transcription was made on the "
        "Apple GPU by mlx_runner.py or omni_runner.py; continue from its "
        "checkpoint, never transcribe here",
    )
    p.add_argument(
        "--pcm",
        default=None,
        help="the recording as 16 kHz mono PCM (transcribe.pcm_copy), read "
        "instead of decoding AUDIO again; AUDIO still names the outputs and "
        "keys the checkpoints",
    )
    p.add_argument("--no-align", action="store_true")
    p.add_argument("--diarize", action="store_true")
    p.add_argument(
        "--diarize-model", default="pyannote/speaker-diarization-community-1"
    )
    p.add_argument("--diarize-device", default="cpu")
    p.add_argument("--min-speakers", type=int, default=None)
    p.add_argument("--max-speakers", type=int, default=None)
    p.add_argument(
        "--resume",
        action="store_true",
        help="reuse checkpoints of an earlier attempt instead of redoing them",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import whisperx
    from whisperx.utils import get_writer

    whisperx.setup_logging(level="info")
    faster_whisper_threads = 4  # whisperx's own default
    if args.threads > 0:
        torch.set_num_threads(args.threads)
        faster_whisper_threads = args.threads

    seconds: dict[str, float] = {}
    skipped: list[str] = []

    # -- 1. transcription ---------------------------------------------------
    # A checkpoint from an earlier attempt (this run, or one that was stopped
    # or failed) is reused only for the same audio bytes and settings.
    key = checkpoint_key(
        args.audio,
        args.model,
        args.compute_type,
        args.language,
        args.chunk_size,
        args.engine,
    )
    reused: list[str] = []
    asr_path = out_dir / ASR_CHECKPOINT
    engine_report: dict = {}
    gpu = args.engine != "whisperx"
    # Another engine's transcription is always read from its checkpoint.
    result = (
        _load_checkpoint(asr_path, key, "transcription") if args.resume or gpu else None
    )
    if result is None and gpu:
        print(
            f"No {args.engine} transcription to continue from in {out_dir}",
            flush=True,
        )
        return 3
    # Decoded only now that there is work to do; the 16 kHz copy if given.
    audio = whisperx.load_audio(args.pcm or args.audio)
    if result is not None and gpu:
        engine_report = result.get("_engine") or {}
        if engine_report.get("fresh"):
            # Made just now by mlx_runner.py: its time counts as this run's.
            seconds["transcription"] = engine_report.get("seconds", 0.0)
            engine_report["fresh"] = False
            result["_engine"] = engine_report
            _save_checkpoint(asr_path, key, result)
        else:
            reused.append("transcription")
            print("Reusing the transcription of an earlier attempt", flush=True)
        result = {k: v for k, v in result.items() if k != "_engine"}
        result["_asr_counts"] = engine_report.get("asr_counts")
    elif result is None:
        stage("transcription")
        t = time.monotonic()
        model = whisperx.load_model(
            args.model,
            device="cpu",
            compute_type=args.compute_type,
            language=args.language,
            threads=faster_whisper_threads,
        )
        result = model.transcribe(
            audio,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            print_progress=True,
            verbose=True,
        )
        count_tokens = _token_counter(model)
        segments = result.get("segments") or []
        result["_asr_counts"] = {
            "segments": len(segments),
            "cut_off": count_cut_off(segments, count_tokens),
        }
        del model
        gc.collect()
        seconds["transcription"] = round(time.monotonic() - t, 1)
        _save_checkpoint(asr_path, key, result)
    else:
        reused.append("transcription")
        print("Reusing the transcription of an earlier attempt", flush=True)
    language = result.get("language") or args.language
    # Counted on the transcription's own segments, before alignment splits
    # them; kept apart so it never reaches the output files.
    asr_counts = result.pop("_asr_counts", None) or {
        "segments": len(result.get("segments") or []),
        "cut_off": count_cut_off(result.get("segments") or []),
    }
    if asr_counts["cut_off"]:
        print(
            f"CUT-OFF {asr_counts['cut_off']} of {asr_counts['segments']} "
            f"segments stopped at Whisper's text limit (chunk {args.chunk_size} s)",
            flush=True,
        )

    # -- 2. alignment -------------------------------------------------------
    aligned = False
    align_path = out_dir / ALIGN_CHECKPOINT
    if args.no_align:
        skipped.append(f"word alignment not run for language {language!r}")
    elif (
        args.resume
        and (cached := _load_checkpoint(align_path, key, "alignment")) is not None
    ):
        reused.append("alignment")
        print("Reusing the alignment of an earlier attempt", flush=True)
        result, aligned = cached, True
    elif result.get("segments"):
        stage("alignment")
        t = time.monotonic()
        try:
            align_model, meta = whisperx.load_align_model(language, "cpu")
            result = whisperx.align(
                result["segments"],
                align_model,
                meta,
                audio,
                "cpu",
                print_progress=True,
            )
            del align_model
            gc.collect()
            aligned = True
            _save_checkpoint(align_path, key, result)
        except Exception as exc:  # keep the transcript whatever failed
            if missing_offline(exc):
                raise  # fetched by a second, online attempt; never skipped
            skipped.append(f"word alignment skipped: {type(exc).__name__}: {exc}")
            print(f"STAGE-FAILED alignment: {exc}", flush=True)
        seconds["alignment"] = round(time.monotonic() - t, 1)

    # -- 3. diarization -----------------------------------------------------
    # On "mps" (the Apple GPU, an experiment) any failure falls back to the
    # CPU, so the experiment can never cost a file its speaker labels.
    diarized = False
    device_used = None
    if args.diarize and result.get("segments"):
        stage("diarization")
        t = time.monotonic()
        from whisperx.diarize import DiarizationPipeline

        devices = [args.diarize_device]
        if args.diarize_device != "cpu":
            devices.append("cpu")
        errors = []
        for device in devices:
            try:
                pipeline = DiarizationPipeline(
                    model_name=args.diarize_model,
                    token=os.environ.get("HF_TOKEN"),
                    device=device,
                )
                refuse_cloud_pipeline(getattr(pipeline, "model", pipeline))
                speakers = pipeline(
                    audio,
                    min_speakers=args.min_speakers,
                    max_speakers=args.max_speakers,
                )
                result = whisperx.assign_word_speakers(speakers, result)
                diarized, device_used = True, device
                break
            except Exception as exc:  # keep the transcript whatever failed
                if missing_offline(exc):
                    raise  # fetched by a second, online attempt; never skipped
                errors.append(f"{device}: {type(exc).__name__}: {exc}")
                print(f"STAGE-FAILED diarization on {device}: {exc}", flush=True)
        if not diarized:
            skipped.append("speaker diarization skipped: " + "; ".join(errors))
        seconds["diarization"] = round(time.monotonic() - t, 1)
    elif not args.diarize:
        skipped.append("speaker diarization not requested")

    # -- 4. output files ----------------------------------------------------
    stage("writing")
    result["language"] = language
    writer = get_writer("all", str(out_dir))
    writer(
        result,
        args.audio,
        {"highlight_words": False, "max_line_count": None, "max_line_width": None},
    )

    _save(
        out_dir / STAGES_FILE,
        {
            "stage_seconds": seconds,
            "language": language,
            "aligned": aligned,
            "diarized": diarized,
            "skipped": skipped,
            # Stages taken from a checkpoint: their time is not in
            # stage_seconds, so such rows are left out of timing figures.
            "reused_stages": reused,
            "diarize_device": device_used or args.diarize_device,
            "chunk_size": args.chunk_size,
            "asr_segments": asr_counts["segments"],
            "cut_off_segments": asr_counts["cut_off"],
            "peak_rss_mb": peak_rss_mb(),
            "versions": merged_versions(engine_report.get("versions"), args.engine),
            # The GPU engine's own process, if one transcribed (mlx_runner).
            "engine_report": {
                k: v for k, v in engine_report.items() if k not in ("fresh", "versions")
            },
        },
    )
    for checkpoint in (asr_path, align_path):
        checkpoint.unlink(missing_ok=True)
    return 0


def run_guarded(entry, argv=None) -> int:
    """A runner's main(), with a missing model turned into its own exit code."""
    try:
        return entry(argv)
    except BaseException as exc:
        if missing_offline(exc):
            print(f"MISSING-MODEL {type(exc).__name__}: {exc}"[:400], flush=True)
            return MISSING_MODEL_EXIT
        raise


if __name__ == "__main__":
    sys.exit(run_guarded(main))

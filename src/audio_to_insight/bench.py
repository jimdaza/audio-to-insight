"""Benchmark logging.

This is thesis data, not telemetry. Efficiency is one of the three outcome
measures the study reports, so a row is written for every file from the very
first run. Retrofitting this later would mean rerunning everything.

One JSONL row per processed file. JSONL because it is append-only, survives a
crash mid-write, and loads into R or pandas in one line.

The real-time factor is wall clock divided by audio duration: 2.0 means a one
hour interview took two hours. It is only interpretable alongside the hardware
and compute type, which is why both are in every row.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audio_to_insight import state

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def tool_versions() -> dict[str, str | None]:
    """Versions of what runs outside the Python environments: ffmpeg decodes
    every recording, libsndfile feeds Omnilingual, uv builds the
    environments and supplies their Python (from Homebrew on a Mac, from
    Debian's packages in the VM's image), and the operating system. Once
    per run."""

    def first_line(cmd: list[str]) -> str | None:
        try:
            out = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30, check=False
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        return out.strip().splitlines()[0] if out.strip() else None

    ffmpeg = first_line(["ffmpeg", "-version"])  # "ffmpeg version 8.0 Copyright ..."
    uv = first_line(["uv", "--version"])  # "uv 0.9.2 (...)"
    if sys.platform == "darwin":
        sndfile = first_line(["brew", "list", "--versions", "libsndfile"])
        system = f"macOS {platform.mac_ver()[0]}"
    else:
        sndfile = first_line(["dpkg-query", "-W", "-f=${Version}", "libsndfile1"])
        system = _os_release() or platform.platform()
    found = {
        "python": platform.python_version(),
        "ffmpeg": ffmpeg.split()[2] if ffmpeg and len(ffmpeg.split()) > 2 else ffmpeg,
        "uv": uv.split()[1] if uv and len(uv.split()) > 1 else uv,
        "libsndfile": sndfile.split()[-1] if sndfile else None,
        "os": system,
    }
    # The VM's image (scripts/vm.sh passes its ID): the exact build that ran.
    if os.environ.get("AUDIO_TO_INSIGHT_IMAGE"):
        found["image"] = os.environ["AUDIO_TO_INSIGHT_IMAGE"]
    return found


def _os_release() -> str | None:
    """ "Debian GNU/Linux 13 (trixie) 13.7" and the like."""
    try:
        text = Path("/etc/os-release").read_text()
    except OSError:
        return None
    pretty = re.search(r'^PRETTY_NAME="?([^"\n]+)"?$', text, re.MULTILINE)
    name = pretty.group(1) if pretty else None
    try:
        point = Path("/etc/debian_version").read_text().strip()
    except OSError:
        point = ""
    return f"{name} {point}".strip() if name else None


def models_on_disk(models_dir: Path | None = None) -> dict[str, str]:
    """Which version of each downloaded model is on this Mac: the Hugging
    Face snapshot commit (models are fetched from their default branch, so
    an upstream change would otherwise go unnoticed), and for files without
    one (torchaudio's alignment models, Omnilingual's checkpoint) the file
    name and size. A superset of what one recording used; the engine and
    model fields say which."""
    if models_dir is None:
        from audio_to_insight import config

        models_dir = config.home_dir() / "models"
    found: dict[str, str] = {}
    hub = Path(os.environ.get("HF_HOME") or models_dir / "huggingface") / "hub"
    for ref in sorted(hub.glob("models--*/refs/main")):
        name = ref.parent.parent.name.removeprefix("models--").replace("--", "/")
        try:
            found[name] = ref.read_text(encoding="utf-8").strip()[:12]
        except OSError:
            continue
    pack = models_dir / "pyannote"
    for manifest in sorted(pack.glob("*/PACK.json")):
        try:
            facts = json.loads(manifest.read_text(encoding="utf-8"))
            found[f"{facts['model']} (model pack)"] = str(facts["revision"])[:12]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    others = [
        Path(os.environ.get("TORCH_HOME") or models_dir / "torch")
        / "hub"
        / "checkpoints",
        Path(os.environ.get("FAIRSEQ2_CACHE_DIR") or models_dir / "fairseq2"),
    ]
    for folder in others:
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in (
                ".pt",
                ".pth",
                ".safetensors",
                ".model",
            ):
                found[path.name] = f"{path.stat().st_size} bytes"
    return found


def _diarize_model() -> str | None:
    try:
        from audio_to_insight import modelpack

        return modelpack.describe()
    except Exception:  # noqa: BLE001 - a benchmark row never fails a run
        return None


def _host_facts() -> dict[str, Any]:
    """Hardware context. Two machines with different core counts are two
    different experimental conditions, so this cannot be omitted."""
    return {
        "host": state.hostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        # The retired Docker setup's thread cap; scripts/native.sh unsets
        # OMP_NUM_THREADS, so native rows say None. Kept: one row schema.
        "cpu_threads_used": int(os.environ.get("OMP_NUM_THREADS", "0")) or None,
        # native-macos (scripts/native.sh). Rows from the retired Docker
        # setup say docker: very different speeds for the same model, so
        # rows must say which, and summarize never pools them.
        "runtime": os.environ.get("AUDIO_TO_INSIGHT_RUNTIME", "unknown"),
        # Outside the lock files (pin everything): recorded, so a transcript
        # can be attributed to them too.
        "tools": tool_versions(),
        "models_on_disk": models_on_disk(),
    }


def record(
    path: str | Path,
    *,
    source_file: str,
    participant_id: str,
    audio_seconds: float,
    wall_seconds: float,
    stage_seconds: dict[str, float],
    model: str,
    compute_type: str,
    batch_size: int,
    language: str | None,
    diarized: bool,
    aligned: bool,
    n_segments: int,
    n_speakers: int,
    fallback_reason: str | None = None,
    error: str | None = None,
    project: str | None = None,
    peak_rss_mb: float | None = None,
    versions: dict[str, str | None] | None = None,
    diarize_device: str | None = None,
    reused_stages: list[str] | None = None,
    chunk_size: int | None = None,
    cut_off_segments: int | None = None,
    engine: dict[str, str] | None = None,
    language_id: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one row. Never raises: a benchmarking failure must not kill a run."""
    row: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": project,
        "source_file": source_file,
        "participant_id": participant_id,
        "audio_seconds": round(audio_seconds, 1),
        "wall_seconds": round(wall_seconds, 1),
        "real_time_factor": (
            round(wall_seconds / audio_seconds, 3) if audio_seconds else None
        ),
        "stage_seconds": stage_seconds,
        "model": model,
        "compute_type": compute_type,
        "batch_size": batch_size,
        "language": language,
        "diarized": diarized,
        "aligned": aligned,
        "n_segments": n_segments,
        "n_speakers": n_speakers,
        "fallback_reason": fallback_reason,
        "error": error,
        # Peak resident memory of the whisperx process. Package versions:
        # what produced this transcript.
        "peak_rss_mb": peak_rss_mb,
        "versions": versions or {},
        "diarize_device": diarize_device,
        # Which diarization model, at which revision when it came from the
        # speaker model pack (modelpack.describe).
        "diarize_model": _diarize_model() if diarized else None,
        # Stages reused from a checkpoint: their time is missing, so this row
        # is left out of timing figures (summarize).
        "reused_stages": reused_stages or [],
        # Seconds of audio per Whisper chunk, and segments its 448-token text
        # limit cut off (text missing): a quality measure, not a timing one.
        "chunk_size": chunk_size,
        "cut_off_segments": cut_off_segments,
        # What transcribed it (engines.Engine.row): engine, engine_model,
        # precision, decoding, engine_device, engine_planned (the route
        # table's choice), word_timing. Rows without it are WhisperX.
        **(engine or {}),
        # Both detectors' answers and the verdict (language_id.LanguageId.row).
        "language_id": language_id,
        # The commit ("-dirty" when the code had uncommitted changes) and its
        # release tag, if it has one (scripts/native.sh sets both).
        "git_sha": os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"),
        "git_tag": os.environ.get("AUDIO_TO_INSIGHT_GIT_TAG") or None,
        **_host_facts(),
    }

    append_row(path, row, with_provenance=False)  # its own, fuller facts above
    return row


def provenance() -> dict[str, Any]:
    """What produced a row, the same in every record (transcription,
    translation, coding): the commit and its release tag, the runtime, the
    machine and the tools outside the locks."""
    return {
        "git_sha": os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"),
        "git_tag": os.environ.get("AUDIO_TO_INSIGHT_GIT_TAG") or None,
        "runtime": os.environ.get("AUDIO_TO_INSIGHT_RUNTIME", "unknown"),
        "host": state.hostname(),
        "machine": platform.machine(),
        "tools": tool_versions(),
    }


def append_row(
    path: str | Path, row: dict[str, Any], with_provenance: bool = True
) -> bool:
    """One JSONL row, appended and flushed to disk: the one writer of every
    record in state/ (bench.jsonl, translation.jsonl, coding.jsonl). Thesis
    data; numbers and file names only, never text. A failure to write it
    never fails the work. Returns whether it was written."""
    if with_provenance:
        row = provenance() | row
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        logger.error("Could not write the row to %s: %s", path, exc)
        return False
    return True


def timing_line(row: dict[str, Any]) -> str:
    """One log line per file from its benchmark row: numbers only, no text."""
    audio, wall = row.get("audio_seconds") or 0, row.get("wall_seconds") or 0
    line = f"{audio / 60:.1f} min audio in {wall / 60:.1f} min"
    if row.get("real_time_factor") is not None:
        line += f" ({row['real_time_factor']:.2f}x real time)"
    stages = row.get("stage_seconds") or {}
    if stages:
        parts = []
        for name, seconds in stages.items():
            part = f"{name} {seconds:.0f} s"
            if name == "diarization" and row.get("diarize_device"):
                part += f" ({row['diarize_device']})"
            parts.append(part)
        line += "; " + ", ".join(parts)
    reused = row.get("reused_stages") or []
    if reused:
        line += "; reused from a saved checkpoint: " + ", ".join(reused)
    return line


def _median(values: list[float]) -> float | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    mid = len(values) // 2
    if len(values) % 2:
        return round(values[mid], 3)
    return round((values[mid - 1] + values[mid]) / 2, 3)


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [r for r in rows if not r.get("error")]
    # Timings only from rows that computed every stage themselves.
    done = [r for r in finished if not r.get("reused_stages")]
    stages: dict[str, list[float]] = {}
    for r in done:
        for name, seconds in (r.get("stage_seconds") or {}).items():
            stages.setdefault(name, []).append(seconds)
    peaks = [r["peak_rss_mb"] for r in done if r.get("peak_rss_mb")]
    return {
        "rows": len(rows),
        "succeeded": len(finished),
        "failed": len(rows) - len(finished),
        "resumed_left_out_of_timings": len(finished) - len(done),
        "total_audio_hours": round(
            sum(r.get("audio_seconds", 0) for r in done) / 3600, 2
        ),
        "total_compute_hours": round(
            sum(r.get("wall_seconds", 0) for r in done) / 3600, 2
        ),
        "median_real_time_factor": _median(
            [r.get("real_time_factor") for r in done if r.get("real_time_factor")]
        ),
        "median_stage_seconds": {k: _median(v) for k, v in sorted(stages.items())},
        "peak_memory_mb_max": max(peaks) if peaks else None,
        "peak_memory_mb_median": _median(peaks),
        "diarized_share": (
            round(sum(1 for r in done if r.get("diarized")) / len(done), 3)
            if done
            else None
        ),
    }


def setup(row: dict[str, Any]) -> str:
    """What produced a row, for grouping: runtime, engine, model, precision,
    decoding, whether language ID ran first (its time is in the row) and
    whether its models were already loaded,
    whether a GPU engine failed first, and where diarization ran.
    Rows written before engines were recorded are WhisperX, beam 5."""
    engine = row.get("engine") or "whisperx"
    decoding = row.get("decoding") or ("beam 5" if engine == "whisperx" else "?")
    parts = [
        row.get("runtime") or "unknown",
        engine,
        str(row.get("engine_model") or row.get("model") or "?"),
        str(row.get("precision") or row.get("compute_type") or "?"),
        decoding,
    ]
    if row.get("language_id"):
        parts.append("with language ID")
        # Its models already loaded by a kept worker: no loading time.
        if row["language_id"].get("models_reused"):
            parts.append("language ID models reused")
        # Whisper's half on the GPU (since 2026-10-28) or on the CPU: its time
        # differs by far, so the two never pool. Older rows say nothing: CPU.
        ran_on = (row["language_id"].get("whisper") or {}).get("ran_on")
        if ran_on and "GPU" in ran_on:
            parts.append("language ID Whisper on the GPU")
    if "decode" in (row.get("stage_seconds") or {}):
        parts.append("decoded once")
    # A row after a GPU failure includes the failed attempt's time, and
    # diarization on the CPU is slower than on the GPU: neither is pooled
    # with clean rows.
    if row.get("engine_fallback"):
        parts.append("after a GPU fallback")
    if row.get("diarize_device"):
        parts.append(f"diarization on {row['diarize_device']}")
    return " / ".join(parts)


def summarize(path: str | Path) -> dict[str, Any]:
    """Aggregate for `make bench` and the methods section.

    Timings are summarised per setup (runtime, engine, model, precision,
    decoding, language ID) and never pooled across them: rows from the
    retired Docker setup and native ones, or from different engines, are
    different machines and code paths (CLAUDE.md).
    """
    target = Path(path)
    if not target.exists():
        return {"rows": 0}

    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    by_setup: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_setup.setdefault(setup(r), []).append(r)
    summary = {"rows": len(rows)}
    if len(by_setup) == 1:
        (only,) = by_setup
        summary.update(_aggregate(rows))
        summary["setup"] = only
        summary["runtime"] = rows[0].get("runtime") or "unknown"
        return summary
    summary["by_setup"] = {k: _aggregate(v) for k, v in sorted(by_setup.items())}
    return summary


def main() -> int:
    """make bench: the timing summary of this machine's rows."""
    from audio_to_insight.config import state_path

    print(json.dumps(summarize(state_path() / "bench.jsonl"), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

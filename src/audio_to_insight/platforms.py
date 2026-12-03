"""What this machine can run: the one place the Mac and the Linux VM differ.

One codebase for the Mac and DKFZ's Linux VM (owner's decision,
2026-10-26). An Apple Silicon Mac runs Whisper (whispermlx), Omnilingual
and diarization on the Apple GPU. Everywhere else (the VM, in Docker; an
Intel Mac) every stage runs on the CPU: WhisperX in float32, Omnilingual in
float32, diarization on the CPU (CLAUDE.md, "Engines and precision": float32
everywhere, except the GPU engines). Only the defaults come from here; config.yaml cannot ask a
machine for a GPU it does not have (engines.check_routes,
config._diarize_device refuse it with what to do).

Tests describe an Apple Silicon Mac unless they say otherwise
(tests/conftest.py; tests/test_platforms.py for the CPU machines).
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path


def apple_gpu() -> bool:
    """An Apple Silicon Mac: the GPU engines (MLX, Metal) can run here."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def device() -> str:
    """Where the stages that can use a GPU run by default: "mps" (the Apple
    GPU) or "cpu"."""
    return "mps" if apple_gpu() else "cpu"


def machine() -> str:
    """For messages: "this Mac" or "this machine"."""
    return "this Mac" if sys.platform == "darwin" else "this machine"


# A container's memory limit: cgroup v2, then v1.
CGROUP_FILES = (
    "/sys/fs/cgroup/memory.max",
    "/sys/fs/cgroup/memory/memory.limit_in_bytes",
)


def _cgroup_limit(files: tuple[str, ...] = CGROUP_FILES) -> float | None:
    """A container's memory limit in bytes, or None."""
    for path in files:
        try:
            raw = Path(path).read_text().strip()
        except OSError:
            continue
        if raw.isdigit() and int(raw) < 1 << 60:  # "max" or a huge number: none
            return float(raw)
    return None


def memory_gb() -> float:
    """The memory this process may use, in GB: the machine's, or a
    container's limit when that is lower (docker run --memory). 0 when it
    cannot be told."""
    total = 0.0
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout
            total = float(int(out.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            total = 0.0
    if not total:
        try:
            total = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (OSError, ValueError, AttributeError):
            total = 0.0
    limit = _cgroup_limit()
    if limit and (not total or limit < total):
        total = limit
    return total / 1024**3


def memory_and_swap_gb() -> float:
    """What a process here may use at its peak, memory and swap together, in
    GB: this process's memory (memory_gb: the machine's, or a container's
    limit) plus the swap it may use, which is the swap that exists
    (/proc/meminfo), or less if a container allows less (cgroup v1 memsw
    minus memory, or v2 swap.max)."""

    def read(path: str) -> float | None:
        try:
            raw = Path(path).read_text().strip()
        except OSError:
            return None
        return float(raw) if raw.isdigit() and int(raw) < 1 << 60 else None

    try:
        info = dict(
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
            if ":" in line
        )
        swap = float(info["SwapTotal"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        swap = 0.0
    allowed = read("/sys/fs/cgroup/memory.swap.max")
    v1_memory = read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v1_both = read("/sys/fs/cgroup/memory/memory.memsw.limit_in_bytes")
    if allowed is None and v1_memory is not None and v1_both is not None:
        allowed = max(0.0, v1_both - v1_memory)
    if allowed is not None:
        swap = min(swap, allowed)
    return memory_gb() + swap / 1024**3

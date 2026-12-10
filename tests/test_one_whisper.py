"""One copy of Whisper per machine (owner, 2026-10-28): on an Apple Silicon
Mac the language check asks Whisper on the GPU (mlx-whisper, the files
transcription reads); on the Linux VM, an Intel Mac or without MLX it stays
on the CPU (faster-whisper). mlx is a stand-in here."""

from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from audio_to_insight import bench, lid_runner

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def fake_mlx(monkeypatch):
    """mlx and mlx_whisper as importable stand-ins; returns what was asked."""
    asked = {}
    core = types.ModuleType("mlx.core")
    core.float16 = "float16"
    mlx = types.ModuleType("mlx")
    mlx.core = core

    class Mel:
        def astype(self, dtype):
            asked["dtype"] = dtype
            return self

    audio = types.ModuleType("mlx_whisper.audio")
    audio.N_FRAMES = 3000

    def log_mel_spectrogram(segment, n_mels):
        asked["seconds"] = len(segment) / lid_runner.RATE
        asked["n_mels"] = n_mels
        return Mel()

    audio.log_mel_spectrogram = log_mel_spectrogram
    audio.pad_or_trim = lambda mel, length, axis: mel
    decoding = types.ModuleType("mlx_whisper.decoding")
    decoding.detect_language = lambda model, mel: (None, {"de": 0.91, "en": 0.05})
    load_models = types.ModuleType("mlx_whisper.load_models")

    def load_model(repo, dtype):
        asked["repo"], asked["load_dtype"] = repo, dtype
        return types.SimpleNamespace(dims=types.SimpleNamespace(n_mels=128))

    load_models.load_model = load_model
    for name, module in {
        "mlx": mlx,
        "mlx.core": core,
        "mlx_whisper": types.ModuleType("mlx_whisper"),
        "mlx_whisper.audio": audio,
        "mlx_whisper.decoding": decoding,
        "mlx_whisper.load_models": load_models,
    }.items():
        # A stand-in needs a module spec: importlib.util.find_spec raises
        # ValueError on __spec__ is None (see test_whispermlx.py).
        module.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package="." not in name
        )
        monkeypatch.setitem(sys.modules, name, module)
    lid_runner._whisper_model.cache_clear()
    yield asked
    lid_runner._whisper_model.cache_clear()


def test_apple_silicon_with_mlx_uses_the_gpu(monkeypatch, fake_mlx):
    monkeypatch.delenv("AUDIO_TO_INSIGHT_LID_WHISPER", raising=False)
    monkeypatch.setattr(lid_runner.sys, "platform", "darwin")
    monkeypatch.setattr(lid_runner.platform, "machine", lambda: "arm64")
    assert lid_runner.whisper_backend() == "mlx"


@pytest.mark.parametrize(
    "system, machine",
    [("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "x86_64")],
)
def test_the_vm_linux_and_intel_macs_use_the_cpu(monkeypatch, system, machine):
    monkeypatch.delenv("AUDIO_TO_INSIGHT_LID_WHISPER", raising=False)
    monkeypatch.setattr(lid_runner.sys, "platform", system)
    monkeypatch.setattr(lid_runner.platform, "machine", lambda: machine)
    assert lid_runner.whisper_backend() == "cpu"


def test_a_mac_without_mlx_uses_the_cpu(monkeypatch):
    monkeypatch.delenv("AUDIO_TO_INSIGHT_LID_WHISPER", raising=False)
    monkeypatch.setattr(lid_runner.sys, "platform", "darwin")
    monkeypatch.setattr(lid_runner.platform, "machine", lambda: "arm64")
    monkeypatch.setitem(sys.modules, "mlx", None)  # import fails
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    assert lid_runner.whisper_backend() == "cpu"


def test_on_the_gpu_it_reads_the_transcription_files_in_float16(fake_mlx):
    audio = np.zeros(90 * lid_runner.RATE, dtype=np.float32)
    found = lid_runner.whisper(audio, [0, 30 * lid_runner.RATE], backend="mlx")
    assert found == [("de", 0.91), ("de", 0.91)]
    assert fake_mlx["repo"] == lid_runner.MLX_WHISPER
    assert fake_mlx["repo"] == "mlx-community/whisper-large-v3-mlx"
    assert fake_mlx["load_dtype"] == fake_mlx["dtype"] == "float16"
    assert fake_mlx["seconds"] == 30  # the same 30 s stretches as on the CPU
    assert fake_mlx["n_mels"] == 128


def test_the_report_says_where_whisper_ran(monkeypatch):
    monkeypatch.setattr(lid_runner, "whisper_backend", lambda: "mlx")
    monkeypatch.setattr(lid_runner, "voxlingua", lambda a, s, d: [("de", 0.9)] * len(s))
    monkeypatch.setattr(lid_runner, "whisper", lambda a, s, b: [("de", 0.8)] * len(s))
    monkeypatch.setattr(lid_runner, "loaded", lambda: False)
    monkeypatch.setattr(lid_runner, "versions", dict)
    report = lid_runner.detect(np.zeros(60 * lid_runner.RATE), 3, Path("."))
    assert report["verdict"] == "de"
    assert "Apple GPU" in report["whisper_large_v3"]["ran_on"]


def test_gpu_and_cpu_language_check_timings_never_pool():
    base = {"engine": "whispermlx", "precision": "float16", "runtime": "native-macos"}
    gpu = {
        **base,
        "language_id": {"whisper": {"ran_on": lid_runner.BACKEND_LABEL["mlx"]}},
    }
    cpu = {
        **base,
        "language_id": {"whisper": {"ran_on": lid_runner.BACKEND_LABEL["cpu"]}},
    }
    old = {**base, "language_id": {"whisper": {}}}
    assert bench.setup(gpu) != bench.setup(cpu)
    assert bench.setup(cpu) == bench.setup(old)  # earlier rows ran on the CPU


def test_the_language_environment_pins_the_gpu_libraries_of_transcription():
    def pins(name):
        found = {}
        for line in (REPO / "requirements" / name).read_text().splitlines():
            if "==" in line and not line.lstrip().startswith("#"):
                package, version = line.split(";")[0].strip().split("==")
                found[package.lower()] = version
        return found

    lid, gpu = pins("lid.lock.txt"), pins("whispermlx.lock.txt")
    for package in ("mlx", "mlx-metal", "mlx-whisper"):
        assert lid[package] == gpu[package], package
    assert "faster-whisper" in lid  # the CPU path stays, for the VM

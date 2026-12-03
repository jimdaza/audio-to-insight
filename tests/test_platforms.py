"""The platform layer: what runs where (platforms.py; CLAUDE.md, "What this
is"). An Apple Silicon Mac uses the Apple GPU; the Linux VM (and an Intel
Mac) runs every stage on the CPU: WhisperX in float32, Omnilingual in
float32, diarization on the CPU. A config that asks the VM for the Apple GPU
is refused with what to do, never quietly turned into a fallback.
"""

from __future__ import annotations

import pytest
from test_transcribe import _fake_run

from audio_to_insight import config, engines, language_id, platforms, transcribe
from audio_to_insight.config import Config, ConfigError
from audio_to_insight.config import envs_dir as config_envs_dir


@pytest.fixture
def linux(monkeypatch):
    """The VM: no Apple GPU (conftest makes every other test a Mac)."""
    monkeypatch.setattr(platforms, "apple_gpu", lambda: False)
    monkeypatch.setattr(platforms.sys, "platform", "linux")
    monkeypatch.delenv("AUDIO_TO_INSIGHT_DIARIZE_DEVICE", raising=False)


def _load(tmp_path, monkeypatch, text=""):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    (config.home_dir() / "state").mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("nextcloud: {remote: nc}\n" + text, encoding="utf-8")
    return Config.load(cfg).transcription


class TestWhichMachine:
    def test_only_apple_silicon_has_the_apple_gpu(self, monkeypatch):
        monkeypatch.undo()  # conftest's stand-in
        for system, cpu, gpu in (
            ("darwin", "arm64", True),
            ("darwin", "x86_64", False),
            ("linux", "x86_64", False),
            ("linux", "aarch64", False),
        ):
            monkeypatch.setattr(platforms.sys, "platform", system)
            monkeypatch.setattr(platforms.platform, "machine", lambda c=cpu: c)
            assert platforms.apple_gpu() is gpu
            assert platforms.device() == ("mps" if gpu else "cpu")

    def test_a_containers_memory_limit_counts(self, monkeypatch):
        monkeypatch.setattr(platforms.sys, "platform", "linux")
        monkeypatch.setattr(platforms.os, "sysconf", lambda name: 4096 * 1024 * 4)
        monkeypatch.setattr(platforms, "_cgroup_limit", lambda: None)
        machine = platforms.memory_gb()
        monkeypatch.setattr(platforms, "_cgroup_limit", lambda: 14 * 1024**3)
        assert platforms.memory_gb() == pytest.approx(min(machine, 14.0))

    def test_language_id_reads_it(self, monkeypatch):
        monkeypatch.setattr(platforms, "memory_gb", lambda: 14.0)
        assert language_id.memory_gb() == 14.0
        monkeypatch.delenv("AUDIO_TO_INSIGHT_LID_KEEP_LOADED")
        # The VM's 16 GB (14 for the container): one process per recording.
        assert language_id.keep_loaded() is False

    def test_the_cgroup_file_is_read(self, tmp_path):
        limit, v1 = tmp_path / "memory.max", tmp_path / "limit_in_bytes"
        files = (str(limit), str(v1))
        assert platforms._cgroup_limit(files) is None  # not in a container
        limit.write_text("15032385536\n")
        assert platforms._cgroup_limit(files) == 15032385536.0
        limit.write_text("max\n")  # no limit set
        v1.write_text("9223372036854771712\n")  # v1's "no limit"
        assert platforms._cgroup_limit(files) is None


class TestConfigOnTheVM:
    def test_defaults_are_the_cpu_engines(self, linux, tmp_path, monkeypatch):
        tr = _load(tmp_path, monkeypatch)
        assert tr.whisper_engine == "whisperx"
        assert tr.diarize_device == "cpu"
        assert tr.omnilingual_precision == "float32"
        assert tr.compute_type == "float32"
        assert tr.engines == {"ka": "omnilingual"}  # the same route table

    def test_the_example_config_works_on_both(self, linux, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (config.home_dir() / "state").mkdir(parents=True)
        tr = Config.load(config.REPO / "config" / "config.example.yaml").transcription
        assert (tr.whisper_engine, tr.diarize_device) == ("whisperx", "cpu")

    @pytest.mark.parametrize(
        "line, says",
        [
            ("transcription: {whisper_engine: whispermlx}\n", "whisper_engine"),
            ("transcription: {diarize_device: mps}\n", "diarize_device"),
            (
                "transcription: {omnilingual_precision: bfloat16}\n",
                "omnilingual_precision",
            ),
        ],
    )
    def test_a_mac_setting_is_refused_with_the_fix(
        self, linux, tmp_path, monkeypatch, line, says
    ):
        with pytest.raises(ConfigError, match=says) as caught:
            _load(tmp_path, monkeypatch, line)
        assert "Remove the" in str(caught.value)

    def test_the_mac_keeps_its_gpu_defaults(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AUDIO_TO_INSIGHT_DIARIZE_DEVICE", raising=False)
        tr = _load(tmp_path, monkeypatch)
        assert (tr.whisper_engine, tr.diarize_device, tr.omnilingual_precision) == (
            "whispermlx",
            "mps",
            "bfloat16",
        )

    def test_a_typo_in_the_device_is_refused(self, tmp_path, monkeypatch):
        with pytest.raises(ConfigError, match="diarize_device"):
            _load(tmp_path, monkeypatch, "transcription: {diarize_device: gpu}\n")


class TestEnginesOnTheVM:
    def test_omnilingual_on_the_cpu_in_float32(self, linux):
        engine = engines.choose(
            "omnilingual", "large-v3", "float32", "whisperx", "float16",
            "omniASR_CTC_1B_v2", "float32",
        )  # fmt: skip
        assert (engine.device, engine.precision) == ("cpu", "float32")
        assert engine.label() == (
            "Omnilingual, omniASR_CTC_1B_v2, float32, greedy (CTC), CPU"
        )

    def test_whisper_is_whisperx_beam_5(self, linux):
        planned = engines.plan("de", {"ka": "omnilingual"}, "whisperx")
        engine = engines.choose(planned, "large-v3", "float32", "whisperx")
        assert engine.label() == "WhisperX, Whisper large-v3, float32, beam 5, CPU"

    def test_no_apple_gpu_engine_in_the_chain(self, linux):
        assert transcribe.chain("omnilingual") == ["omnilingual"]
        assert transcribe.chain("whispermlx") == []
        assert transcribe.chain("whisperx") == []

    def test_the_mac_chain_is_unchanged(self):
        assert transcribe.chain("omnilingual") == ["omnilingual", "whispermlx"]

    def test_omnilingual_is_asked_for_the_cpu(self, linux, tmp_path):
        cmd = transcribe._omni_command(
            tmp_path / "a.m4a",
            tmp_path,
            model="omniASR_CTC_1B_v2",
            precision="float32",
            language="ka",
        )
        assert cmd[cmd.index("--device") + 1] == "cpu"

    def test_omnilingual_fails_whisperx_takes_over(self, linux, monkeypatch, tmp_path):
        python = transcribe.side_python("omnilingual")
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\n")
        report = {
            "stage_seconds": {"transcription": 30.0},
            "language": "ka",
            "aligned": True,
            "diarized": True,
            "skipped": [],
            "versions": {},
        }
        calls = _fake_run(
            monkeypatch,
            tmp_path,
            [(False, "transcription"), (True, "writing")],
            report,
        )
        result = transcribe.run(
            tmp_path / "a.m4a",
            tmp_path,
            engine="omnilingual",
            omni_precision="float32",
            detected_language="ka",
        )
        omni, cpu = calls
        assert omni[omni.index("--device") + 1] == "cpu"
        assert "--engine" not in cpu  # WhisperX itself
        assert result.engine == "whisperx"
        assert "whispermlx" not in (result.engine_fallback or "")


def test_the_environments_can_live_in_the_image(monkeypatch, tmp_path):
    """The VM's image holds the Python environments; the data volume only
    models and working data (docker/Dockerfile)."""
    assert config_envs_dir() == config.home_dir()
    monkeypatch.setenv("AUDIO_TO_INSIGHT_ENVS", str(tmp_path / "envs"))
    assert transcribe.side_python("omnilingual") == (
        tmp_path / "envs" / "venv-omnilingual" / "bin" / "python"
    )
    assert language_id.lid_python() == tmp_path / "envs" / "venv-lid" / "bin" / "python"


def test_memory_and_swap_counts_what_exists(monkeypatch):
    """The VM's doctor fails when memory and swap cannot hold Whisper's
    float32 load (about 13.4 GB, measured in the image). A container may be
    allowed swap the machine does not have: only the swap that exists
    counts (2026-10-29: 4 GB allowed, none there)."""
    files = {"/proc/meminfo": "MemTotal: 16000000 kB\nSwapTotal: 0 kB\n"}
    real = platforms.Path

    class Fake(type(real())):
        def read_text(self, *a, **k):
            if str(self) in files:
                return files[str(self)]
            raise OSError(str(self))

    monkeypatch.setattr(platforms, "Path", Fake)
    monkeypatch.setattr(platforms, "memory_gb", lambda: 13.0)
    files["/sys/fs/cgroup/memory/memory.limit_in_bytes"] = str(13 * 1024**3)
    files["/sys/fs/cgroup/memory/memory.memsw.limit_in_bytes"] = str(17 * 1024**3)
    assert platforms.memory_and_swap_gb() == pytest.approx(13.0)  # no swap there
    files["/proc/meminfo"] = "MemTotal: 16000000 kB\nSwapTotal: 8388608 kB\n"
    assert platforms.memory_and_swap_gb() == pytest.approx(17.0)  # 4 of 8 allowed
    del files["/sys/fs/cgroup/memory/memory.memsw.limit_in_bytes"]
    files["/sys/fs/cgroup/memory.swap.max"] = "max"
    assert platforms.memory_and_swap_gb() == pytest.approx(21.0)  # all of it

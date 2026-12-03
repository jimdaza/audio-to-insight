"""Step 4 of the 2026-10-16 audit: every bench row names what produced it,
including what lies outside the lock files (pin everything, hard rule 6).

  - The Hugging Face snapshot of every downloaded model (fetched from the
    default branch, so an upstream change would otherwise go unnoticed),
    and name and size of the model files that have no snapshot.
  - Python in every environment, ffmpeg, uv and libsndfile.
"""

from __future__ import annotations

import subprocess

from audio_to_insight import bench, whisperx_runner


def test_models_on_disk(tmp_path, monkeypatch):
    for var in ("HF_HOME", "TORCH_HOME", "FAIRSEQ2_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    hub = tmp_path / "huggingface" / "hub"
    for repo, commit in {
        "models--Systran--faster-whisper-large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
        "models--pyannote--speaker-diarization-community-1": "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
    }.items():
        (hub / repo / "refs").mkdir(parents=True)
        (hub / repo / "refs" / "main").write_text(commit + "\n")
    torch = tmp_path / "torch" / "hub" / "checkpoints"
    torch.mkdir(parents=True)
    (torch / "wav2vec2_fairseq_base_ls960_asr_ls960.pth").write_bytes(b"x" * 10)
    omni = tmp_path / "fairseq2" / "assets" / "abc"
    omni.mkdir(parents=True)
    (omni / "omniASR-CTC-1B-v2.pt").write_bytes(b"y" * 7)
    (omni / "notes.txt").write_text("not a model")

    assert bench.models_on_disk(tmp_path) == {
        "Systran/faster-whisper-large-v3": "edaa852ec7e1",
        "pyannote/speaker-diarization-community-1": "3533c8cf8e36",
        "wav2vec2_fairseq_base_ls960_asr_ls960.pth": "10 bytes",
        "omniASR-CTC-1B-v2.pt": "7 bytes",
    }


def test_tool_versions(monkeypatch):
    answers = {
        "ffmpeg": "ffmpeg version 8.0 Copyright (c) 2000-2025 the FFmpeg developers\n",
        "uv": "uv 0.9.2 (Homebrew 2025-10-01)\n",
        "brew": "libsndfile 1.2.2_1\n",
    }

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=answers[cmd[0]], stderr="")

    monkeypatch.setattr(bench.subprocess, "run", run)
    monkeypatch.setattr(bench.sys, "platform", "darwin")
    bench.tool_versions.cache_clear()
    try:
        tools = bench.tool_versions()
    finally:
        bench.tool_versions.cache_clear()
    assert tools["ffmpeg"] == "8.0"
    assert tools["uv"] == "0.9.2"
    assert tools["libsndfile"] == "1.2.2_1"
    assert tools["python"].count(".") == 2
    assert tools["os"].startswith("macOS")


def test_tool_versions_in_the_vm_image(monkeypatch):
    """Debian's libsndfile, the OS and the image the run came from."""
    answers = {
        "ffmpeg": "ffmpeg version 7.1.3-0+deb13u1 Copyright (c) 2000-2025\n",
        "uv": "uv 0.11.32\n",
        "dpkg-query": "1.2.2-2+b1",
    }

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=answers[cmd[0]], stderr="")

    monkeypatch.setattr(bench.subprocess, "run", run)
    monkeypatch.setattr(bench.sys, "platform", "linux")
    monkeypatch.setenv("AUDIO_TO_INSIGHT_IMAGE", "sha256:abc")
    bench.tool_versions.cache_clear()
    try:
        tools = bench.tool_versions()
    finally:
        bench.tool_versions.cache_clear()
    assert tools["ffmpeg"] == "7.1.3-0+deb13u1"
    assert tools["libsndfile"] == "1.2.2-2+b1"
    assert tools["image"] == "sha256:abc"
    assert tools["os"]


def test_missing_tools_are_none(monkeypatch):
    def run(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(bench.subprocess, "run", run)
    bench.tool_versions.cache_clear()
    try:
        tools = bench.tool_versions()
    finally:
        bench.tool_versions.cache_clear()
    assert tools["ffmpeg"] is None and tools["uv"] is None


def test_every_environment_names_its_python():
    assert whisperx_runner.versions()["python"].count(".") == 2
    merged = whisperx_runner.merged_versions({"python": "3.12.11"}, "whispermlx")
    assert merged["whispermlx python"] == "3.12.11"  # never replaces the pipeline's


def test_a_row_carries_tools_and_models(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "tool_versions", lambda: {"ffmpeg": "8.0"})
    monkeypatch.setattr(bench, "models_on_disk", lambda: {"a/b": "123"})
    monkeypatch.setenv("AUDIO_TO_INSIGHT_GIT_TAG", "v0.2.0")
    monkeypatch.setenv("AUDIO_TO_INSIGHT_GIT_SHA", "abc1234-dirty")
    row = bench.record(
        tmp_path / "bench.jsonl",
        project="P",
        source_file="ID1/R.m4a",
        participant_id="ID1",
        audio_seconds=1.0,
        wall_seconds=1.0,
        stage_seconds={},
        model="large-v3",
        compute_type="float16",
        batch_size=8,
        language="de",
        diarized=True,
        aligned=True,
        n_segments=1,
        n_speakers=1,
    )
    assert row["tools"] == {"ffmpeg": "8.0"}
    assert row["models_on_disk"] == {"a/b": "123"}
    assert row["git_tag"] == "v0.2.0" and row["git_sha"].endswith("-dirty")

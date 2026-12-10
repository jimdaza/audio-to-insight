"""Whisper on the Apple GPU (whispermlx, float16) with the WhisperX fallback.

Owner's decision (2026-10-09, docs/design/GPU-ENGINES.md, step 2): Whisper
runs as whispermlx in float16 on the Apple GPU; if that fails, WhisperX on
the CPU in float32 transcribes instead, and the bench row, the DOCX header
and RUN_REPORT.txt say so. MLX cannot run here: what is tested is the hand-
over (mlx_runner's checkpoint, read by whisperx_runner), the fallback in
transcribe.run, the engine record, and process_one end to end.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from test_no_overwrite import run, world  # noqa: F401 - the pipeline fixture
from test_transcribe import _fake_run
from test_whisperx_runner import fake  # noqa: F401 - the whisperx stand-in

from audio_to_insight import (
    config,
    engines,
    mlx_runner,
    pipeline,
    report,
    transcribe,
    whisperx_runner,
)
from audio_to_insight.config import Config, ConfigError

ENGINE_REPORT = {
    "engine": "whispermlx",
    "model_repo": "mlx-community/whisper-large-v3-mlx",
    "precision": "float16",
    "device": "mps",
    "decoding": "greedy",
    "seconds": 42.0,
    "peak_rss_mb": 900.0,
    "gpu_peak_mb": 3500.0,
    "versions": {"whispermlx": "3.14.0", "mlx": "0.32.3"},
    "asr_counts": {"segments": 1, "cut_off": 0},
}


# -- the hand-over: mlx_runner's checkpoint, read by whisperx_runner ------------


def _gpu_checkpoint(tmp_path, fresh=True, **key_overrides):
    audio = tmp_path / "rec.m4a"
    audio.write_bytes(b"audio")
    out = tmp_path / "out"
    out.mkdir()
    key = whisperx_runner.checkpoint_key(
        **{
            "audio": str(audio),
            "model": "large-v3",
            "compute_type": "float16",
            "language": None,
            "chunk_size": 30,
            "engine": "whispermlx",
            **key_overrides,
        }
    )
    whisperx_runner._save_checkpoint(
        out / whisperx_runner.ASR_CHECKPOINT,
        key,
        {
            "segments": [{"start": 0, "end": 1, "text": "hola"}],
            "language": "es",
            "_engine": {**ENGINE_REPORT, "fresh": fresh},
        },
    )
    return audio, out


def _continue(audio, out, *extra):
    code = whisperx_runner.main(
        [
            str(audio),
            str(out),
            "--diarize",
            "--engine",
            "whispermlx",
            "--compute-type",
            "float16",
            *extra,
        ]
    )
    stages = out / whisperx_runner.STAGES_FILE
    return code, json.loads(stages.read_text()) if stages.exists() else None


class TestHandOver:
    def test_fresh_gpu_transcription_counts_as_this_runs(self, fake, tmp_path):  # noqa: F811
        audio, out = _gpu_checkpoint(tmp_path)
        code, stages = _continue(audio, out)
        assert code == 0
        # WhisperX never transcribes: alignment and diarization only.
        assert "transcribe" not in fake.calls and "load_model" not in fake.calls
        assert fake.calls[:2] == ["load_align_model:es", "align"]
        assert stages["stage_seconds"]["transcription"] == 42.0
        assert stages["reused_stages"] == []
        assert stages["engine_report"]["gpu_peak_mb"] == 3500.0
        assert stages["engine_report"]["device"] == "mps"
        assert stages["versions"]["whispermlx"] == "3.14.0"
        assert "whisperx" in stages["versions"]
        assert stages["asr_segments"] == 1 and stages["cut_off_segments"] == 0

    def test_a_resumed_gpu_transcription_is_left_out_of_timings(
        self,
        fake,  # noqa: F811
        tmp_path,
    ):
        audio, out = _gpu_checkpoint(tmp_path, fresh=False)
        code, stages = _continue(audio, out, "--resume")
        assert code == 0
        assert stages["reused_stages"] == ["transcription"]
        assert "transcription" not in stages["stage_seconds"]

    def test_no_gpu_transcription_is_an_error_not_a_cpu_run(self, fake, tmp_path):  # noqa: F811
        audio = tmp_path / "rec.m4a"
        audio.write_bytes(b"audio")
        code, _ = _continue(audio, tmp_path / "out")
        assert code == 3
        assert "transcribe" not in fake.calls

    def test_other_settings_do_not_reuse_it(self, fake, tmp_path):  # noqa: F811
        audio, out = _gpu_checkpoint(tmp_path, compute_type="float32")
        code, _ = _continue(audio, out)
        assert code == 3

    def test_whisperx_checkpoints_keep_their_key(self, tmp_path):
        """Checkpoints saved before engines existed stay valid."""
        (tmp_path / "a").write_bytes(b"x")
        key = whisperx_runner.checkpoint_key(
            str(tmp_path / "a"), "large-v3", "float32", None, 30
        )
        assert set(key) == {"audio", "model", "compute_type", "language"}

    def test_mlx_runner_resume_keeps_the_checkpoint_without_mlx(self, tmp_path):
        """--resume with a matching checkpoint returns before importing MLX
        (which this machine does not have)."""
        audio, out = _gpu_checkpoint(tmp_path, fresh=False)
        assert mlx_runner.main([str(audio), str(out), "--resume"]) == 0

    def test_mlx_runner_defaults_are_the_owners_decision(self):
        args = mlx_runner.parse_args(["a", "b"])
        assert args.precision == "float16" and args.model == "large-v3"
        assert args.chunk_size == 30

    def test_mlx_runner_stays_standalone(self):
        """It runs with `python -I` in venv-whispermlx: besides the standard
        library, only whisperx_runner (stdlib only) at module level."""
        source = Path(mlx_runner.__file__).read_text(encoding="utf-8")
        top = [
            line
            for line in source.splitlines()
            if line.startswith(("import ", "from ")) and "__future__" not in line
        ]
        assert all(
            line.split()[1].split(".")[0]
            in {
                "argparse",
                "os",
                "platform",
                "sys",
                "time",
                "importlib",
                "pathlib",
                "whisperx_runner",
            }
            for line in top
        ), top
        runner_source = Path(whisperx_runner.__file__).read_text(encoding="utf-8")
        assert "\nimport whisperx" not in runner_source.split("def main")[0]


# -- transcribe.run: GPU first, WhisperX on the CPU as the fallback --------------


def _install_mlx_python():
    python = transcribe.mlx_python()
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)


REPORT = {
    "stage_seconds": {"transcription": 42.0, "alignment": 1.0, "diarization": 2.0},
    "language": "es",
    "aligned": True,
    "diarized": True,
    "skipped": [],
    "peak_rss_mb": 2100.0,
    "versions": {"whisperx": "3.8.6", "whispermlx": "3.14.0"},
    "engine_report": {k: v for k, v in ENGINE_REPORT.items() if k != "versions"},
}


class TestRun:
    def test_gpu_then_alignment_and_diarization(self, monkeypatch, tmp_path):
        _install_mlx_python()
        calls = _fake_run(
            monkeypatch, tmp_path, [(True, "transcription"), (True, "writing")], REPORT
        )
        result = transcribe.run(
            tmp_path / "a.m4a", tmp_path, engine="whispermlx", precision="float16"
        )
        mlx, cpu = calls
        assert str(transcribe.MLX_RUNNER) in mlx and "--resume" in mlx
        assert mlx[mlx.index("--precision") + 1] == "float16"
        assert cpu[cpu.index("--engine") + 1] == "whispermlx"
        assert cpu[cpu.index("--compute-type") + 1] == "float16"
        assert result.engine == "whispermlx" and result.engine_device == "mps"
        assert result.engine_fallback is None
        assert result.engine_report["gpu_peak_mb"] == 3500.0

    def test_gpu_failure_falls_back_to_whisperx_cpu_float32(
        self, monkeypatch, tmp_path
    ):
        _install_mlx_python()
        calls = _fake_run(
            monkeypatch,
            tmp_path,
            [(False, "transcription"), (True, "writing")],
            {**REPORT, "engine_report": {}},
        )
        result = transcribe.run(
            tmp_path / "a.m4a", tmp_path, engine="whispermlx", precision="float16"
        )
        _, cpu = calls
        assert "--engine" not in cpu
        assert cpu[cpu.index("--compute-type") + 1] == "float32"
        assert result.engine == "whisperx" and result.engine_device == "cpu"
        assert result.engine_fallback.startswith("whispermlx failed")

    def test_missing_environment_falls_back(self, monkeypatch, tmp_path):
        calls = _fake_run(
            monkeypatch, tmp_path, [(True, "writing")], {**REPORT, "engine_report": {}}
        )
        result = transcribe.run(tmp_path / "a.m4a", tmp_path, engine="whispermlx")
        assert len(calls) == 1 and "--engine" not in calls[0]
        assert "make update" in result.engine_fallback

    def test_whisperx_alone_is_unchanged(self, monkeypatch, tmp_path):
        _install_mlx_python()
        calls = _fake_run(
            monkeypatch, tmp_path, [(True, "writing")], {**REPORT, "engine_report": {}}
        )
        result = transcribe.run(tmp_path / "a.m4a", tmp_path)
        assert len(calls) == 1 and "--engine" not in calls[0]
        assert result.engine == "whisperx" and result.engine_fallback is None


# -- the engine record ----------------------------------------------------------


class TestEngineRecord:
    def test_whisper_runs_on_the_gpu_by_default(self):
        engine = engines.choose("whispermlx", "large-v3", "float32")
        assert (engine.name, engine.precision, engine.decoding, engine.device) == (
            "whispermlx",
            "float16",
            "greedy",
            "mps",
        )

    def test_whisperx_can_still_be_chosen(self):
        engine = engines.choose("whisperx", "large-v3", "float32", "whisperx")
        assert (engine.name, engine.precision, engine.decoding, engine.device) == (
            "whisperx",
            "float32",
            "beam 5",
            "cpu",
        )

    def test_fallback_is_recorded(self):
        planned = engines.choose("whispermlx", "large-v3", "float32")
        ran = engines.fell_back(
            planned, "whisperx", "cpu", "GPU transcription failed: x"
        )
        assert ran.name == "whisperx" and ran.precision == "float32"
        assert ran.planned == "whispermlx"
        assert ran.row()["engine_fallback"] == "GPU transcription failed: x"
        assert ran.label().endswith("(fallback: GPU transcription failed: x)")

    def test_no_fallback_keeps_the_gpu_engine(self):
        planned = engines.choose("whispermlx", "large-v3", "float32")
        assert engines.fell_back(planned, "whispermlx", "mps", None) is planned

    def _load(self, tmp_path, monkeypatch, text):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (config.home_dir() / "state").mkdir(parents=True)
        cfg = tmp_path / "c.yaml"
        cfg.write_text("nextcloud: {remote: nc}\n" + text, encoding="utf-8")
        return Config.load(cfg).transcription

    def test_precision_default_is_float16(self, tmp_path, monkeypatch):
        assert self._load(tmp_path, monkeypatch, "").whisper_precision == "float16"

    def test_float32_is_allowed_for_comparison(self, tmp_path, monkeypatch):
        tr = self._load(
            tmp_path, monkeypatch, "transcription: {whisper_precision: float32}\n"
        )
        assert tr.whisper_precision == "float32"

    def test_other_precisions_are_refused(self, tmp_path, monkeypatch):
        with pytest.raises(ConfigError, match="whisper_precision"):
            self._load(
                tmp_path, monkeypatch, "transcription: {whisper_precision: int8}\n"
            )


def test_report_lists_gpu_fallbacks():
    text = report.build(
        "P",
        when=datetime(2026, 10, 9, tzinfo=timezone.utc),
        host="mac",
        code=None,
        total=1,
        done_now=["ID1/REC001.m4a"],
        not_done=[],
        issues=[],
        translation=None,
        needs_attention="x",
        fallback=[("ID1/REC001.m4a", "GPU transcription failed: Metal error")],
    )
    assert "GPU FALLBACK" in text
    assert "  Recordings/ID1/REC001.m4a: GPU transcription failed: Metal error" in text


# -- end to end through process_one ---------------------------------------------


def _rows(w):
    return [json.loads(line) for line in w.config.bench_path.read_text().splitlines()]


class TestPipeline:
    def _transcribed_by(self, monkeypatch, engine, device, fallback=None, report=None):
        def transcribed(audio, out, **kwargs):
            assert kwargs["engine"] == "whispermlx"
            assert kwargs["precision"] == "float16"
            result = self.inner(audio, out, **kwargs)
            result.engine, result.engine_device = engine, device
            result.engine_fallback, result.engine_report = fallback, report or {}
            return result

        self.inner = transcribe.run  # the world fixture's fake
        monkeypatch.setattr(transcribe, "run", transcribed)

    def test_gpu_transcription_is_recorded(self, world, monkeypatch):  # noqa: F811
        self._transcribed_by(
            monkeypatch, "whispermlx", "mps", report={"gpu_peak_mb": 3500.0}
        )
        pipeline._FALLBACK.clear()
        assert run(world) == pipeline.DONE_NOW
        (row,) = _rows(world)
        assert row["engine"] == "whispermlx"
        assert row["precision"] == "float16" and row["compute_type"] == "float16"
        assert row["decoding"] == "greedy" and row["engine_device"] == "mps"
        assert row["gpu_peak_mb"] == 3500.0
        assert row["engine_fallback"] is None
        assert pipeline._FALLBACK == []

    def test_fallback_is_recorded_and_reported(self, world, monkeypatch):  # noqa: F811
        self._transcribed_by(
            monkeypatch, "whisperx", "cpu", fallback="GPU transcription failed: x"
        )
        pipeline._FALLBACK.clear()
        assert run(world) == pipeline.DONE_NOW
        (row,) = _rows(world)
        assert row["engine"] == "whisperx" and row["engine_planned"] == "whispermlx"
        assert row["precision"] == "float32" and row["decoding"] == "beam 5"
        assert row["engine_fallback"] == "GPU transcription failed: x"
        assert pipeline._FALLBACK == [
            ("ID1/REC001.m4a", "whisperx transcribed: GPU transcription failed: x")
        ]
        pipeline._FALLBACK.clear()


# -- mlx_runner.main end to end, against stand-ins for MLX and whispermlx -------


@pytest.fixture
def mlx(monkeypatch):
    """Stand-ins for mlx, mlx_whisper and whispermlx, recording what the
    runner asked for."""
    import importlib.machinery
    import sys
    import types

    seen: dict = {"dtypes": []}

    core = types.ModuleType("mlx.core")
    core.float16, core.float32, core.bfloat16 = "f16", "f32", "bf16"
    core.default_device = lambda: "Device(gpu, 0)"
    core.get_peak_memory = lambda: 3 * 1024 * 1024 * 1024

    class Weight:
        def __init__(self, dtype):
            self.dtype = dtype

        def astype(self, dtype):
            return Weight(dtype)

    class Model:
        num_languages = 100

        def __init__(self, dtype):
            self.weights = {"encoder": Weight("f16"), "heads": Weight("int64")}
            seen["dtypes"].append(dtype)

        def parameters(self):
            return self.weights

        def update(self, new):
            self.weights = new

    utils = types.ModuleType("mlx.utils")
    utils.tree_map = lambda fn, tree: {k: fn(v) for k, v in tree.items()}
    utils.tree_flatten = lambda tree: list(tree.items())

    mlx_whisper = types.ModuleType("mlx_whisper")

    def transcribe(*a, **k):
        seen["fp16"] = k.get("fp16")
        return {}

    mlx_whisper.transcribe = transcribe
    load_models = types.ModuleType("mlx_whisper.load_models")
    load_models.load_model = lambda repo, dtype: Model(dtype)
    holder = types.ModuleType("mlx_whisper.transcribe")
    holder.ModelHolder = type("ModelHolder", (), {"model": None, "model_path": None})
    tokenizer = types.ModuleType("mlx_whisper.tokenizer")
    tokenizer.get_tokenizer = lambda multilingual, num_languages: types.SimpleNamespace(
        encode=lambda text: text.split()
    )

    whispermlx = types.ModuleType("whispermlx")

    class Pipeline:
        def transcribe(self, audio, language, chunk_size, print_progress):
            seen["chunk_size"] = chunk_size
            mlx_whisper.transcribe("chunk", fp16=None)  # as whispermlx calls it
            return {
                "language": "es",
                "segments": [
                    {"start": 0.0, "end": 2.5, "text": "hola", "avg_logprob": -0.2},
                    {"start": 3.0, "end": 4.0, "text": "cut �"},
                ],
            }

    def load_model(name, device, language, vad_options):
        seen["vad_device"] = device
        return Pipeline()

    whispermlx.load_model = load_model
    asr = types.ModuleType("whispermlx.asr")
    asr._resolve_mlx_model = lambda name: f"mlx-community/whisper-{name}-mlx"
    audio = types.ModuleType("whispermlx.audio")
    audio.load_audio = lambda path: "AUDIO"

    for name, module in {
        "mlx": types.ModuleType("mlx"),
        "mlx.core": core,
        "mlx.utils": utils,
        "mlx_whisper": mlx_whisper,
        "mlx_whisper.load_models": load_models,
        "mlx_whisper.transcribe": holder,
        "mlx_whisper.tokenizer": tokenizer,
        "whispermlx": whispermlx,
        "whispermlx.asr": asr,
        "whispermlx.audio": audio,
    }.items():
        # A stand-in needs a module spec: importlib.util.find_spec raises
        # ValueError on __spec__ is None (transformers probes packages at
        # import, and mlx_runner._quiet imports lightning and transformers).
        module.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package="." not in name
        )
        monkeypatch.setitem(sys.modules, name, module)
    return seen


def test_mlx_runner_then_whisperx_runner(mlx, fake, tmp_path, capsys):  # noqa: F811
    audio = tmp_path / "rec.m4a"
    audio.write_bytes(b"audio")
    out = tmp_path / "out"
    assert mlx_runner.main([str(audio), str(out)]) == 0
    # float16 throughout: the model, every chunk, voice detection on the CPU.
    assert mlx["dtypes"] == ["f16"] and mlx["fp16"] is True
    assert mlx["vad_device"] == "cpu" and mlx["chunk_size"] == 30
    printed = capsys.readouterr().out
    assert "STAGE transcription" in printed
    assert "Transcript: [0.0 --> 2.5] hola" in printed
    checkpoint = json.loads((out / whisperx_runner.ASR_CHECKPOINT).read_text())
    assert checkpoint["key"]["engine"] == "whispermlx"
    assert checkpoint["key"]["compute_type"] == "float16"
    assert checkpoint["result"]["segments"][0] == {
        "start": 0.0,
        "end": 2.5,
        "text": "hola",
    }
    engine = checkpoint["result"]["_engine"]
    assert engine["fresh"] and engine["device"] == "mps"
    assert engine["gpu_peak_mb"] == 3072.0
    assert engine["asr_counts"] == {"segments": 2, "cut_off": 1}

    code, stages = _continue(audio, out)
    assert code == 0
    assert "transcribe" not in fake.calls
    assert stages["language"] == "es"
    assert stages["cut_off_segments"] == 1 and stages["asr_segments"] == 2
    assert stages["engine_report"]["precision"] == "float16"
    assert "transcription" in stages["stage_seconds"]
    assert stages["reused_stages"] == []


def test_mlx_runner_refuses_a_model_not_in_its_precision(mlx, tmp_path, monkeypatch):
    import sys

    sys.modules["mlx.utils"].tree_map = lambda fn, tree: tree  # no cast
    audio = tmp_path / "rec.m4a"
    audio.write_bytes(b"audio")
    with pytest.raises(SystemExit, match="not float32"):
        mlx_runner.main([str(audio), str(tmp_path / "out"), "--precision", "float32"])

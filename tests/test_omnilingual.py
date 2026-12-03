"""Omnilingual for the languages the route table sends to it (step 3).

Owner's decisions (2026-10-09, docs/design/GPU-ENGINES.md): Georgian is
transcribed by Omnilingual (omniASR_CTC_1B_v2) on the Apple GPU in bfloat16,
exactly as the owner's try-out measured it; word alignment, diarization and
the DOCX are the same steps as for Whisper. If Omnilingual fails, whispermlx
takes over, then WhisperX on the CPU. The model cannot run here: what is
tested is the cutting (against the try-out's own function), omni_runner.main
against a stand-in for the library, the hand-over to whisperx_runner, the
fallback chain in transcribe.run, the engine record, and process_one end to
end.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from test_no_overwrite import run, world  # noqa: F401 - the pipeline fixture
from test_transcribe import _fake_run
from test_whisperx_runner import fake  # noqa: F401 - the whisperx stand-in

from audio_to_insight import (
    config,
    docx_export,
    engines,
    language_id,
    omni_runner,
    pipeline,
    transcribe,
    whisperx_runner,
)
from audio_to_insight.config import Config, ConfigError

REPO = Path(__file__).resolve().parent.parent
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")


def _trial():
    """The owner's try-out (lab/asr_trial/trial.py), loaded by path."""
    spec = importlib.util.spec_from_file_location(
        "trial", REPO / "lab" / "asr_trial" / "trial.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- the cutting: exactly the try-out's -----------------------------------------


class TestPieces:
    @pytest.mark.parametrize("seconds", [5, 20, 21, 61, 600])
    def test_cuts_as_the_try_out_does(self, seconds):
        rng = np.random.default_rng(seconds)
        audio = (rng.standard_normal(seconds * 16000) * 0.1).astype(np.float32)
        audio[:: 16000 * 7] = 0.0  # some quiet moments
        assert omni_runner.split_points(audio) == _trial().split_points(audio)

    def test_every_piece_is_under_the_models_40_s_limit(self):
        audio = np.ones(3600 * 16000, dtype=np.float32) * 0.1
        pieces = omni_runner.split_points(audio)
        assert all((b - a) / 16000 <= 20.0 for a, b in pieces)
        assert pieces[0][0] == 0 and pieces[-1][1] == len(audio)
        assert all(p[1] == q[0] for p, q in itertools.pairwise(pieces))

    def test_stays_standalone(self):
        """It runs with `python -I` in venv-omnilingual: besides the standard
        library and numpy, only whisperx_runner (stdlib only) at module
        level."""
        source = Path(omni_runner.__file__).read_text(encoding="utf-8")
        top = [
            line
            for line in source.splitlines()
            if line.startswith(("import ", "from ")) and "__future__" not in line
        ]
        allowed = {
            "argparse",
            "platform",
            "os",
            "subprocess",
            "sys",
            "tempfile",
            "time",
            "wave",
            "importlib",
            "pathlib",
            "numpy",
            "whisperx_runner",
        }
        assert all(line.split()[1].split(".")[0] in allowed for line in top), top


# -- omni_runner.main, against a stand-in for the library ------------------------


@pytest.fixture
def omni(monkeypatch):
    """Stand-ins for torch and omnilingual_asr, recording what was asked."""
    seen: dict = {"calls": []}

    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bf16", "f32"
    torch.mps = types.SimpleNamespace(driver_allocated_memory=lambda: 4 * 1024**3)

    class Pipeline:
        def __init__(self, model_card, device, dtype):
            seen.update(model=model_card, device=device, dtype=dtype)

        def transcribe(self, files, batch_size):
            seen["calls"].append((len(files), batch_size))
            for f in files:
                seconds = Path(f).stat().st_size / 32000
                assert seconds <= 20.1, "a piece over 20 s reached the model"
            # The first piece is silence: CTC writes nothing for it.
            return [
                "" if Path(f).name == "piece0000.wav" else f"ტექსტი {Path(f).stem}"
                for f in files
            ]

    pipeline_module = types.ModuleType("omnilingual_asr.models.inference.pipeline")
    pipeline_module.ASRInferencePipeline = Pipeline
    for name, module in {
        "torch": torch,
        "omnilingual_asr": types.ModuleType("omnilingual_asr"),
        "omnilingual_asr.models": types.ModuleType("omnilingual_asr.models"),
        "omnilingual_asr.models.inference": types.ModuleType(
            "omnilingual_asr.models.inference"
        ),
        "omnilingual_asr.models.inference.pipeline": pipeline_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return seen


def _recording(tmp_path, seconds=65) -> Path:
    """A real audio file (stereo, 44.1 kHz, as recorders write them)."""
    audio = tmp_path / "rec.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=300:duration={seconds}",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(audio),
        ],
        check=True,
    )
    return audio


def _continue(audio, out, *extra):
    code = whisperx_runner.main(
        [
            str(audio),
            str(out),
            "--diarize",
            "--engine",
            "omnilingual",
            "--compute-type",
            "bfloat16",
            "--language",
            "ka",
            "--model",
            "omniASR_CTC_1B_v2",
            *extra,
        ]
    )
    stages = out / whisperx_runner.STAGES_FILE
    return code, json.loads(stages.read_text()) if stages.exists() else None


@needs_ffmpeg
def test_omni_runner_then_whisperx_runner(fake, omni, tmp_path, capsys):  # noqa: F811
    audio = _recording(tmp_path)
    out = tmp_path / "out"
    assert omni_runner.main([str(audio), str(out), "--language", "ka"]) == 0
    # As measured: the 1B CTC model, bfloat16, on the Apple GPU, eight pieces
    # per call, two per forward pass.
    assert omni["model"] == "omniASR_CTC_1B_v2"
    assert omni["dtype"] == "bf16" and omni["device"] == "mps"
    assert omni["calls"] == [(4, 2)]  # 65 s: four pieces of about 20 s
    printed = capsys.readouterr().out
    assert "STAGE transcription" in printed and "Progress: 100.00%" in printed
    checkpoint = json.loads((out / whisperx_runner.ASR_CHECKPOINT).read_text())
    assert checkpoint["key"]["engine"] == "omnilingual"
    assert checkpoint["key"]["compute_type"] == "bfloat16"
    result = checkpoint["result"]
    assert result["language"] == "ka"
    # One segment per piece with text; the silent first piece is left out.
    starts = [s["start"] for s in result["segments"]]
    assert len(starts) == 3 and starts[0] > 15.0
    assert abs(result["segments"][-1]["end"] - 65.0) < 0.1  # the encoder pads a little
    engine = result["_engine"]
    assert engine["fresh"] and engine["pieces"] == 4
    assert engine["gpu_peak_mb"] == 4096.0
    assert engine["asr_counts"] == {"segments": 3, "cut_off": 0}
    # The 16 kHz copy and the pieces are gone.
    assert not list(out.glob(".omni-*"))

    code, stages = _continue(audio, out)
    assert code == 0
    assert "transcribe" not in fake.calls
    # Georgian word alignment, then speakers, as for Whisper.
    assert fake.calls[:2] == ["load_align_model:ka", "align"]
    assert stages["language"] == "ka"
    assert stages["engine_report"]["precision"] == "bfloat16"
    assert "omnilingual-asr" in stages["versions"]
    assert stages["reused_stages"] == []


@needs_ffmpeg
def test_omni_runner_resume_keeps_the_checkpoint(omni, tmp_path):
    audio = _recording(tmp_path, seconds=10)
    out = tmp_path / "out"
    assert omni_runner.main([str(audio), str(out), "--language", "ka"]) == 0
    omni["calls"].clear()
    assert omni_runner.main([str(audio), str(out), "--language", "ka", "--resume"]) == 0
    assert omni["calls"] == []  # nothing transcribed again


def test_omni_runner_needs_the_language():
    with pytest.raises(SystemExit):
        omni_runner.parse_args(["a", "b"])


# -- transcribe.run: Omnilingual, then whispermlx, then WhisperX ------------------


def _install(*engines_installed):
    for engine in engines_installed:
        python = transcribe.side_python(engine)
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\n")
        python.chmod(0o755)


REPORT = {
    "stage_seconds": {"transcription": 30.0, "alignment": 1.0, "diarization": 2.0},
    "language": "ka",
    "aligned": True,
    "diarized": True,
    "skipped": [],
    "peak_rss_mb": 2100.0,
    "versions": {"whisperx": "3.8.6", "omnilingual-asr": "0.2.0"},
    "engine_report": {"device": "mps", "precision": "bfloat16", "gpu_peak_mb": 4096.0},
}


class TestChain:
    def _run(self, monkeypatch, tmp_path, outcomes, **kwargs):
        calls = _fake_run(monkeypatch, tmp_path, outcomes, REPORT)
        result = transcribe.run(
            tmp_path / "a.m4a",
            tmp_path,
            engine="omnilingual",
            detected_language="ka",
            **kwargs,
        )
        return calls, result

    def test_omnilingual_then_alignment_and_diarization(self, monkeypatch, tmp_path):
        _install("omnilingual", "whispermlx")
        calls, result = self._run(
            monkeypatch, tmp_path, [(True, "transcription"), (True, "writing")]
        )
        omni, cpu = calls
        assert str(transcribe.OMNI_RUNNER) in omni and "--resume" in omni
        assert omni[omni.index("--language") + 1] == "ka"
        assert omni[omni.index("--precision") + 1] == "bfloat16"
        assert omni[omni.index("--model") + 1] == "omniASR_CTC_1B_v2"
        assert cpu[cpu.index("--engine") + 1] == "omnilingual"
        assert cpu[cpu.index("--compute-type") + 1] == "bfloat16"
        assert cpu[cpu.index("--language") + 1] == "ka"
        # The same key as omni_runner's checkpoint, or it would not be found.
        assert cpu[cpu.index("--model") + 1] == "omniASR_CTC_1B_v2"
        assert result.engine == "omnilingual" and result.engine_fallback is None

    def test_omnilingual_fails_whispermlx_takes_over(self, monkeypatch, tmp_path):
        _install("omnilingual", "whispermlx")
        calls, result = self._run(
            monkeypatch,
            tmp_path,
            [(False, "transcription"), (True, "transcription"), (True, "writing")],
        )
        _, mlx, cpu = calls
        assert str(transcribe.MLX_RUNNER) in mlx
        assert mlx[mlx.index("--precision") + 1] == "float16"
        assert cpu[cpu.index("--engine") + 1] == "whispermlx"
        assert "--language" not in cpu  # Whisper detects its own, as benchmarked
        assert cpu[cpu.index("--model") + 1] == "large-v3"
        assert result.engine == "whispermlx"
        assert result.engine_fallback.startswith("omnilingual failed")

    def test_both_gpu_engines_fail_whisperx_on_the_cpu(self, monkeypatch, tmp_path):
        _install("omnilingual", "whispermlx")
        calls, result = self._run(
            monkeypatch,
            tmp_path,
            [(False, "transcription"), (False, "transcription"), (True, "writing")],
        )
        cpu = calls[2]
        assert "--engine" not in cpu
        assert cpu[cpu.index("--compute-type") + 1] == "float32"
        assert result.engine == "whisperx"
        assert "omnilingual failed" in result.engine_fallback
        assert "whispermlx failed" in result.engine_fallback

    def test_no_fallback_wanted(self, monkeypatch, tmp_path):
        """A forced run whose fallback's output exists: stop, try nothing else."""
        _install("omnilingual", "whispermlx")
        with pytest.raises(transcribe.TranscriptionError, match="no other engine"):
            self._run(
                monkeypatch,
                tmp_path,
                [(False, "transcription")],
                allow_fallback=False,
            )

    def test_not_installed(self, monkeypatch, tmp_path):
        _install("whispermlx")
        calls, result = self._run(
            monkeypatch, tmp_path, [(True, "transcription"), (True, "writing")]
        )
        assert str(transcribe.MLX_RUNNER) in calls[0]
        assert result.engine == "whispermlx"
        assert "omnilingual is not installed" in result.engine_fallback

    def test_without_an_agreed_language_omnilingual_is_not_tried(
        self, monkeypatch, tmp_path
    ):
        _install("omnilingual", "whispermlx")
        calls = _fake_run(
            monkeypatch, tmp_path, [(True, "transcription"), (True, "writing")], REPORT
        )
        result = transcribe.run(tmp_path / "a.m4a", tmp_path, engine="omnilingual")
        assert str(transcribe.OMNI_RUNNER) not in calls[0]
        assert result.engine == "whispermlx"


# -- the engine record and the config ------------------------------------------


class TestRecord:
    def test_fallback_to_whispermlx_is_recorded(self):
        chosen = engines.choose("omnilingual", "large-v3", "float32")
        ran = engines.fell_back(chosen, "whispermlx", "mps", "omnilingual failed: x")
        assert ran.label() == (
            "whispermlx, Whisper large-v3, float16, greedy, Apple GPU "
            "(fallback: omnilingual failed: x)"
        )
        assert ran.planned == "omnilingual"

    def _load(self, tmp_path, monkeypatch, text):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (config.home_dir() / "state").mkdir(parents=True)
        cfg = tmp_path / "c.yaml"
        cfg.write_text("nextcloud: {remote: nc}\n" + text, encoding="utf-8")
        return Config.load(cfg).transcription

    def test_defaults_are_the_owners_decisions(self, tmp_path, monkeypatch):
        tr = self._load(tmp_path, monkeypatch, "")
        assert tr.omnilingual_model == "omniASR_CTC_1B_v2"
        assert tr.omnilingual_precision == "bfloat16"

    def test_other_precisions_are_refused(self, tmp_path, monkeypatch):
        with pytest.raises(ConfigError, match="omnilingual_precision"):
            self._load(
                tmp_path,
                monkeypatch,
                "transcription: {omnilingual_precision: float16}\n",
            )

    def test_example_config(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (config.home_dir() / "state").mkdir(parents=True)
        tr = Config.load(REPO / "config" / "config.example.yaml").transcription
        assert tr.engines == {"ka": "omnilingual"}
        assert (tr.omnilingual_model, tr.omnilingual_precision) == (
            "omniASR_CTC_1B_v2",
            "bfloat16",
        )


# -- end to end through process_one: a Georgian recording -----------------------


class TestPipeline:
    def test_georgian_goes_to_omnilingual_and_says_so(self, world, monkeypatch):  # noqa: F811
        monkeypatch.setattr(
            language_id,
            "run",
            lambda audio, work, pcm=None: language_id.LanguageId(
                verdict="ka",
                voxlingua107={"language": "ka", "votes": "5/5"},
                whisper={"language": "ka", "votes": "5/5"},
                seconds=20.0,
            ),
        )
        inner = transcribe.run  # the world fixture's fake
        asked = {}

        def transcribed(audio, out, **kwargs):
            asked.update(kwargs)
            result = inner(audio, out, **kwargs)
            result.engine, result.engine_device = "omnilingual", "mps"
            result.engine_report = {"gpu_peak_mb": 4096.0, "peak_rss_mb": 1800.0}
            return result

        monkeypatch.setattr(transcribe, "run", transcribed)
        written = {}
        plain = docx_export.write

        def write(json_path, docx_path, provenance=None, **kwargs):
            written.update(provenance or {})
            return plain(json_path, docx_path, provenance=provenance, **kwargs)

        monkeypatch.setattr(docx_export, "write", write)
        assert run(world) == pipeline.DONE_NOW
        assert asked["engine"] == "omnilingual"
        assert asked["detected_language"] == "ka"
        assert asked["omni_precision"] == "bfloat16"
        assert asked["precision"] == "float16"  # whispermlx, if it has to step in
        (row,) = [
            json.loads(line)
            for line in world.config.bench_path.read_text().splitlines()
        ]
        assert row["engine"] == "omnilingual"
        assert row["model"] == row["engine_model"] == "omniASR_CTC_1B_v2"
        assert row["precision"] == row["compute_type"] == "bfloat16"
        assert row["decoding"] == "greedy (CTC)"
        assert row["gpu_peak_mb"] == 4096.0
        # The DOCX header: everything as for Whisper, the Engine line says
        # Omnilingual, and its Model line the Omnilingual model.
        assert written["engine"] == (
            "Omnilingual, omniASR_CTC_1B_v2, bfloat16, greedy (CTC), Apple GPU"
        )
        assert written["model"] == "omniASR_CTC_1B_v2"
        assert written["compute_type"] == "bfloat16"


def test_engine_versions_never_replace_the_pipeline_torch(monkeypatch):
    """Alignment and diarization ran with the pipeline's torch; the engine's
    own torch is kept under its own name."""
    from audio_to_insight import whisperx_runner as wr

    monkeypatch.setattr(wr, "versions", lambda: {"whisperx": "3.8.6", "torch": "2.8.0"})
    merged = wr.merged_versions(
        {"omnilingual-asr": "0.2.0", "torch": "2.6.0"}, "omnilingual"
    )
    assert merged == {
        "whisperx": "3.8.6",
        "torch": "2.8.0",
        "omnilingual-asr": "0.2.0",
        "omnilingual torch": "2.6.0",
    }


# -- decoded once (2026-10-16) ------------------------------------------------------


@needs_ffmpeg
def test_one_16k_copy_for_every_step(fake, omni, tmp_path, monkeypatch):  # noqa: F811
    """The pipeline decodes the recording once; Omnilingual and the
    whisperx runner read that copy, and the checkpoint still matches the
    original audio."""
    audio = _recording(tmp_path, seconds=30)
    out = tmp_path / "out"
    out.mkdir()
    pcm = transcribe.pcm_copy(audio, out)
    import wave

    with wave.open(str(pcm)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)

    def no_second_decode(*a, **k):
        raise AssertionError("decoded again")

    monkeypatch.setattr(omni_runner, "to_wav", no_second_decode)
    args = [str(audio), str(out), "--language", "ka", "--pcm", str(pcm)]
    assert omni_runner.main(args) == 0
    assert pcm.exists()  # the pipeline deletes it, not the runner

    loaded = []
    monkeypatch.setattr(sys.modules["whisperx"], "load_audio", loaded.append)
    code, _ = _continue(audio, out, "--pcm", str(pcm))
    assert code == 0 and loaded == [str(pcm)]


def test_unreadable_audio_gives_no_copy(tmp_path):
    bad = tmp_path / "bad.m4a"
    bad.write_bytes(b"not audio")
    assert transcribe.pcm_copy(bad, tmp_path) is None
    assert not (tmp_path / transcribe.PCM_NAME).exists()


def test_every_command_carries_the_copy(tmp_path):
    pcm = tmp_path / transcribe.PCM_NAME
    audio, out = tmp_path / "a.m4a", tmp_path
    omni = transcribe._omni_command(
        audio, out, model="m", precision="bfloat16", language="ka", pcm=pcm
    )
    mlx = transcribe._mlx_command(
        audio,
        out,
        model="m",
        precision="float16",
        language=None,
        chunk_size=30,
        pcm=pcm,
    )
    runner = transcribe._build_command(
        audio,
        out,
        model="m",
        compute_type="float32",
        batch_size=8,
        threads=None,
        language=None,
        diarize=False,
        min_speakers=None,
        max_speakers=None,
        pcm=pcm,
    )
    for cmd in (omni, mlx, runner):
        assert cmd[cmd.index("--pcm") + 1] == str(pcm)

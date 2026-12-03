"""Language ID before transcription, and the engine route table.

Owner's decisions (2026-10-09, docs/design/GPU-ENGINES.md): the language is
detected from the audio, never from a marker; VoxLingua107 and Whisper must
agree, otherwise UNCERTAIN, which goes to Whisper and into RUN_REPORT.txt. A
route table in config.yaml picks the engine. Step 1: only WhisperX is built,
so the route is recorded, not followed. Language ID never fails a recording.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from test_no_overwrite import run, world  # noqa: F401 - the pipeline fixture

from audio_to_insight import (
    bench,
    config,
    docx_export,
    engines,
    language_id,
    lid_runner,
    pipeline,
    report,
)
from audio_to_insight.config import Config, ConfigError

RATE = lid_runner.RATE

AGREED = {
    "verdict": "ka",
    "voxlingua107": {
        "language": "ka",
        "votes": "5/5",
        "share": 1.0,
        "probability": 0.91,
        "others": {"ka": 5},
        "seconds": 4.2,
    },
    "whisper_large_v3": {
        "language": "ka",
        "votes": "4/5",
        "share": 0.8,
        "probability": 0.7,
        "others": {"ka": 4, "ru": 1},
        "seconds": 20.5,
    },
    "audio_seconds": 1284.0,
}
DISAGREED = {
    **AGREED,
    "verdict": "UNCERTAIN",
    "whisper_large_v3": {**AGREED["whisper_large_v3"], "language": "ru"},
}


# -- the detectors' algorithm (lid_runner) -------------------------------------


class TestAlgorithm:
    def test_short_audio_is_judged_once_from_the_start(self):
        assert lid_runner.sample_starts(np.zeros(5 * RATE), 5, 10) == [0]

    def test_samples_spread_over_the_recording_and_fit_inside_it(self):
        audio = np.zeros(600 * RATE, dtype=np.float32)
        starts = lid_runner.sample_starts(audio, 5, 30)
        assert len(starts) == 5
        assert starts == sorted(starts)
        assert all(0 <= s <= len(audio) - 30 * RATE for s in starts)

    def test_the_loudest_stretch_near_each_point_is_taken(self):
        audio = np.zeros(600 * RATE, dtype=np.float32)
        audio[65 * RATE : 75 * RATE] = 0.5  # speech near the 10% point
        (first, *_) = lid_runner.sample_starts(audio, 5, 10)
        assert 60 * RATE <= first <= 70 * RATE

    def test_majority(self):
        found = lid_runner.majority([("ka", 0.9), ("ka", 0.7), ("ru", 0.6)])
        assert found["language"] == "ka"
        assert found["votes"] == "2/3"
        assert found["share"] == 0.67
        assert found["probability"] == 0.8

    def test_no_answers(self):
        assert lid_runner.majority([])["language"] is None

    def test_verdict_needs_agreement_and_clear_majorities(self):
        def say(lang, share):
            return {"language": lang, "share": share}

        assert lid_runner.verdict(say("ka", 1.0), say("ka", 0.6)) == "ka"
        assert lid_runner.verdict(say("ka", 1.0), say("ru", 1.0)) == "UNCERTAIN"
        # Agreeing, but one detector split: not good enough.
        assert lid_runner.verdict(say("ar", 0.4), say("ar", 1.0)) == "UNCERTAIN"
        assert lid_runner.verdict(say("ar", 0.5), say("ar", 1.0)) == "UNCERTAIN"

    def test_the_runner_stays_standalone(self):
        """It runs with `python -I` in its own environment: no import of the
        pipeline's package (or anything but the standard library and numpy)
        at module level."""
        text = Path(lid_runner.__file__).read_text(encoding="utf-8")
        assert "audio_to_insight" not in text.split('"""', 2)[2]
        top = [
            line
            for line in text.splitlines()
            if line.startswith(("import ", "from ")) and "__future__" not in line
        ]
        assert all(
            line.split()[1].split(".")[0]
            in {
                "argparse",
                "functools",
                "os",
                "platform",
                "json",
                "sys",
                "time",
                "wave",
                "collections",
                "pathlib",
            }
            or line == "import numpy as np"
            for line in top
        ), top

    def test_try_out_uses_the_same_code(self):
        trial = Path(__file__).resolve().parent.parent / "lab/asr_trial/lid.py"
        assert "from lid_runner import" in trial.read_text(encoding="utf-8")


# -- running it (language_id) ---------------------------------------------------


def _fake_lid(monkeypatch, body: str) -> None:
    """A stand-in for venv-lid's python: called as
    `python -I lid_runner.py WAV OUT --models DIR`."""
    python = language_id.lid_python()
    python.parent.mkdir(parents=True)
    python.write_text(f"#!{sys.executable}\nimport sys, json, time\n{body}\n")
    python.chmod(0o755)
    monkeypatch.setattr(
        language_id, "_to_wav", lambda audio, wav: wav.write_bytes(b"x")
    )


def _audio(tmp_path) -> Path:
    audio = tmp_path / "REC001.m4a"
    audio.write_bytes(b"audio")
    return audio


class TestRun:
    def test_agreed(self, tmp_path, monkeypatch):
        _fake_lid(
            monkeypatch,
            f"open(sys.argv[4], 'w').write({json.dumps(json.dumps(AGREED))})",
        )
        found = language_id.run(_audio(tmp_path), tmp_path)
        assert found.language == "ka" and not found.uncertain and found.error is None
        assert found.describe() == "ka (VoxLingua107 ka 5/5, Whisper ka 4/5, agreed)"
        # The 16 kHz copy and the JSON are not left behind.
        assert sorted(p.name for p in tmp_path.iterdir()) == ["REC001.m4a"]

    def test_disagreed(self, tmp_path, monkeypatch):
        _fake_lid(
            monkeypatch,
            f"open(sys.argv[4], 'w').write({json.dumps(json.dumps(DISAGREED))})",
        )
        found = language_id.run(_audio(tmp_path), tmp_path)
        assert found.uncertain and found.language is None and found.error is None
        assert found.describe() == "UNCERTAIN (VoxLingua107 ka 5/5, Whisper ru 4/5)"

    def test_environment_missing(self, tmp_path):
        found = language_id.run(_audio(tmp_path), tmp_path)
        assert found.uncertain
        assert "make update" in found.error

    def test_crash(self, tmp_path, monkeypatch):
        _fake_lid(
            monkeypatch,
            "sys.stderr.write('Traceback\\nOSError: no model\\n'); sys.exit(3)",
        )
        found = language_id.run(_audio(tmp_path), tmp_path)
        assert found.uncertain
        assert found.error == "exit 3: OSError: no model"
        assert "did not run" in found.describe()

    def test_unreadable_output(self, tmp_path, monkeypatch):
        _fake_lid(monkeypatch, "open(sys.argv[4], 'w').write('not json')")
        found = language_id.run(_audio(tmp_path), tmp_path)
        assert found.uncertain and "JSONDecodeError" in found.error

    def test_timeout(self, tmp_path, monkeypatch):
        _fake_lid(monkeypatch, "time.sleep(5)")
        monkeypatch.setattr(language_id, "TIMEOUT_SECONDS", 0.5)
        found = language_id.run(_audio(tmp_path), tmp_path)
        assert found.uncertain and "timeout" in found.error

    def test_ffmpeg_fails(self, tmp_path, monkeypatch):
        _fake_lid(monkeypatch, "")

        def broken(audio, wav):
            raise subprocess.CalledProcessError(1, "ffmpeg", stderr="Invalid data\n")

        monkeypatch.setattr(language_id, "_to_wav", broken)
        found = language_id.run(_audio(tmp_path), tmp_path)
        assert found.uncertain and "Invalid data" in found.error

    def test_row_holds_codes_and_numbers(self):
        found = language_id.LanguageId(
            verdict="ka",
            voxlingua107=AGREED["voxlingua107"],
            whisper=AGREED["whisper_large_v3"],
            seconds=30.0,
        )
        row = found.row()
        assert row["verdict"] == "ka"
        assert row["voxlingua107"] == {
            "language": "ka",
            "votes": "5/5",
            "share": 1.0,
            "probability": 0.91,
            "seconds": 4.2,
        }
        assert row["error"] is None and row["seconds"] == 30.0


# -- the route table (engines, config) ------------------------------------------


class TestRoutes:
    def test_plan(self):
        routes = {"ka": "omnilingual", "de": "whisper"}
        assert engines.plan("ka", routes, "whispermlx") == "omnilingual"
        assert engines.plan("de", routes, "whispermlx") == "whispermlx"
        assert engines.plan("ar", routes, "whispermlx") == "whispermlx"
        # UNCERTAIN: Whisper.
        assert engines.plan(None, routes, "whisperx") == "whisperx"

    def test_georgian_goes_to_omnilingual(self):
        engine = engines.choose("omnilingual", "large-v3", "float32")
        assert engine.name == "omnilingual" and engine.planned == "omnilingual"
        assert not engine.substituted
        assert engine.label() == (
            "Omnilingual, omniASR_CTC_1B_v2, bfloat16, greedy (CTC), Apple GPU"
        )
        assert engine.row() == {
            "engine": "omnilingual",
            "engine_model": "omniASR_CTC_1B_v2",
            "precision": "bfloat16",
            "decoding": "greedy (CTC)",
            "engine_device": "mps",
            "engine_planned": "omnilingual",
            "word_timing": "wav2vec2",
            "engine_fallback": None,
        }

    def test_other_languages_go_to_whisper_on_the_gpu(self):
        engine = engines.choose("whispermlx", "large-v3", "float32")
        assert (
            engine.label() == "whispermlx, Whisper large-v3, float16, greedy, Apple GPU"
        )

    def test_check_routes(self):
        assert engines.check_routes({"KA": "Omnilingual"}, None) == (
            {"ka": "omnilingual"},
            "whispermlx",
        )
        assert engines.check_routes(None, "whisperx") == ({}, "whisperx")

    @pytest.mark.parametrize(
        "routes, whisper",
        [
            (["ka"], None),
            ({"georgian": "omnilingual"}, None),
            ({"ka": "fastconformer"}, None),
            ({"ka": "omnilingual"}, "whisper.cpp"),
        ],
    )
    def test_bad_tables_are_refused(self, routes, whisper):
        with pytest.raises(engines.RouteError):
            engines.check_routes(routes, whisper)

    def _load(self, tmp_path, monkeypatch, transcription: str):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (config.home_dir() / "state").mkdir(parents=True)
        cfg = tmp_path / "c.yaml"
        cfg.write_text("nextcloud: {remote: nc}\n" + transcription, encoding="utf-8")
        return Config.load(cfg)

    def test_defaults_are_the_owners_decisions(self, tmp_path, monkeypatch):
        tr = self._load(tmp_path, monkeypatch, "").transcription
        assert tr.engines == {"ka": "omnilingual"}
        assert tr.whisper_engine == "whispermlx"

    def test_an_empty_table_sends_everything_to_whisper(self, tmp_path, monkeypatch):
        tr = self._load(
            tmp_path, monkeypatch, "transcription: {engines: {}}\n"
        ).transcription
        assert tr.engines == {}

    def test_a_language_moves_with_one_line(self, tmp_path, monkeypatch):
        tr = self._load(
            tmp_path,
            monkeypatch,
            "transcription:\n  engines:\n    ka: omnilingual\n    ar: omnilingual\n",
        ).transcription
        assert tr.engines == {"ka": "omnilingual", "ar": "omnilingual"}

    def test_a_bad_table_stops_the_run(self, tmp_path, monkeypatch):
        with pytest.raises(ConfigError, match="not a language code"):
            self._load(
                tmp_path, monkeypatch, "transcription: {engines: {xx-1: whisper}}\n"
            )

    def test_example_config_holds_the_decisions(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (config.home_dir() / "state").mkdir(parents=True)
        repo = Path(__file__).resolve().parent.parent
        tr = Config.load(repo / "config" / "config.example.yaml").transcription
        assert tr.engines == {"ka": "omnilingual"}
        assert tr.whisper_engine == "whispermlx"


# -- where it is recorded -------------------------------------------------------


def test_report_lists_uncertain_recordings():
    text = report.build(
        "Pilot Test",
        when=datetime(2026, 10, 9, tzinfo=timezone.utc),
        host="mac",
        code="abc1234",
        total=1,
        done_now=["ID1/REC001.m4a"],
        not_done=[],
        issues=[],
        translation=None,
        needs_attention="x",
        uncertain=[
            ("ID1/REC001.m4a", "UNCERTAIN (VoxLingua107 ar 3/5, Whisper fa 4/5)")
        ],
    )
    assert "LANGUAGE UNCERTAIN" in text
    assert (
        "  Recordings/ID1/REC001.m4a: UNCERTAIN (VoxLingua107 ar 3/5, Whisper fa 4/5)"
        in text
    )


def test_report_without_uncertain_recordings_has_no_section():
    text = report.build(
        "P",
        when=datetime(2026, 10, 9, tzinfo=timezone.utc),
        host="mac",
        code=None,
        total=0,
        done_now=[],
        not_done=[],
        issues=[],
        translation=None,
        needs_attention="x",
    )
    assert "LANGUAGE UNCERTAIN" not in text


def test_docx_header_names_engine_and_language_check(tmp_path):
    json_path = tmp_path / "t.json"
    json_path.write_text(
        json.dumps({"language": "ka", "segments": []}), encoding="utf-8"
    )
    out = docx_export.write(
        json_path,
        tmp_path / "t.docx",
        provenance={
            "engine": "WhisperX, Whisper large-v3, float32, beam 5, CPU",
            "language_id": "ka (VoxLingua107 ka 5/5, Whisper ka 4/5, agreed)",
        },
    )
    text = "\n".join(p.text for p in Document(str(out)).paragraphs)
    assert "Engine: WhisperX, Whisper large-v3, float32, beam 5, CPU" in text
    assert "Language check: ka (VoxLingua107 ka 5/5, Whisper ka 4/5, agreed)" in text


BENCH_ROW = {
    "source_file": "ID1/REC001.m4a",
    "participant_id": "ID1",
    "audio_seconds": 60.0,
    "stage_seconds": {"transcription": 50.0},
    "model": "large-v3",
    "compute_type": "float32",
    "batch_size": 8,
    "language": "ka",
    "diarized": True,
    "aligned": True,
    "n_segments": 3,
    "n_speakers": 2,
}


class TestBench:
    def test_row_records_engine_and_language_id(self, tmp_path):
        engine = engines.cpu_whisperx("large-v3", "float32", "omnilingual")
        row = bench.record(
            tmp_path / "b.jsonl",
            wall_seconds=120.0,
            engine=engine.row(),
            language_id={"verdict": "ka"},
            **BENCH_ROW,
        )
        assert row["engine"] == "whisperx"
        assert row["engine_planned"] == "omnilingual"
        assert row["precision"] == "float32" and row["decoding"] == "beam 5"
        assert row["language_id"] == {"verdict": "ka"}

    def test_setups_are_never_pooled(self, tmp_path, monkeypatch):
        path = tmp_path / "b.jsonl"
        monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "native-macos")
        # A row from before engines were recorded, and one with language ID.
        bench.record(path, wall_seconds=120.0, **BENCH_ROW)
        bench.record(
            path,
            wall_seconds=180.0,
            engine=engines.cpu_whisperx("large-v3", "float32", "whispermlx").row(),
            language_id={"verdict": "de"},
            **BENCH_ROW,
        )
        summary = bench.summarize(path)
        assert set(summary["by_setup"]) == {
            "native-macos / whisperx / large-v3 / float32 / beam 5",
            "native-macos / whisperx / large-v3 / float32 / beam 5 / with language ID",
        }

    def test_one_setup_stays_flat(self, tmp_path, monkeypatch):
        path = tmp_path / "b.jsonl"
        monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "native-macos")
        bench.record(path, wall_seconds=120.0, **BENCH_ROW)
        summary = bench.summarize(path)
        assert summary["runtime"] == "native-macos"
        assert (
            summary["setup"] == "native-macos / whisperx / large-v3 / float32 / beam 5"
        )
        assert summary["median_real_time_factor"] == 2.0


# -- end to end through process_one (Nextcloud and WhisperX faked) --------------


def _lid_says(monkeypatch, found: language_id.LanguageId) -> None:
    monkeypatch.setattr(language_id, "run", lambda audio, work, pcm=None: found)


class TestPipeline:
    def test_agreed_language_is_routed_and_recorded(self, world, monkeypatch):  # noqa: F811
        world.config.transcription.engines = {"ka": "omnilingual"}
        _lid_says(
            monkeypatch,
            language_id.LanguageId(
                verdict="ka",
                voxlingua107=AGREED["voxlingua107"],
                whisper=AGREED["whisper_large_v3"],
                seconds=25.0,
            ),
        )
        pipeline._UNCERTAIN.clear()
        assert run(world) == pipeline.DONE_NOW
        (row,) = [
            json.loads(line)
            for line in world.config.bench_path.read_text().splitlines()
        ]
        assert row["engine"] == "whisperx"  # the only engine built so far
        assert row["engine_planned"] == "omnilingual"
        assert row["language_id"]["verdict"] == "ka"
        assert row["stage_seconds"]["language_id"] == 25.0
        assert pipeline._UNCERTAIN == []

    def test_uncertain_goes_to_whisper_and_the_report(self, world, monkeypatch):  # noqa: F811
        _lid_says(monkeypatch, language_id.failed("its environment is not installed"))
        pipeline._UNCERTAIN.clear()
        assert run(world) == pipeline.DONE_NOW
        (row,) = [
            json.loads(line)
            for line in world.config.bench_path.read_text().splitlines()
        ]
        assert row["engine_planned"] == "whispermlx"
        assert row["language_id"]["verdict"] == "UNCERTAIN"
        assert pipeline._UNCERTAIN == [
            (
                "ID1/REC001.m4a",
                (
                    "UNCERTAIN: language ID did not run (its environment is not "
                    "installed); transcribed with whisperx"
                ),
            )
        ]
        pipeline._UNCERTAIN.clear()

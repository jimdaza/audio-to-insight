"""The whisperx call: command, live output, and what reaches the log.

whisperx itself is not run; a small Python script stands in for it and prints
what whisperx prints.
"""

import logging
import sys
import textwrap
from pathlib import Path
from typing import ClassVar

from audio_to_insight import config, transcribe


def _command(**overrides):
    args = {
        "model": "large-v3",
        "compute_type": "float32",
        "batch_size": 8,
        "threads": None,
        "language": None,
        "diarize": True,
        "min_speakers": None,
        "max_speakers": None,
    }
    args.update(overrides)
    return transcribe._build_command(Path("a.m4a"), Path("out"), **args)


class TestCommand:
    def test_runs_the_staged_runner_in_this_python(self):
        cmd = _command()
        assert cmd[:3] == [sys.executable, "-m", "audio_to_insight.whisperx_runner"]

    def test_threads_left_to_whisperx_by_default(self):
        assert "--threads" not in _command()

    def test_threads_passed_when_set(self):
        cmd = _command(threads=3)
        assert cmd[cmd.index("--threads") + 1] == "3"

    def test_diarization_model_and_device_are_named(self):
        cmd = _command(diarize_device="mps")
        assert cmd[cmd.index("--diarize-model") + 1] == transcribe.DIARIZE_MODEL
        assert cmd[cmd.index("--diarize-device") + 1] == "mps"

    def test_float32_kept(self):
        cmd = _command()
        assert cmd[cmd.index("--compute-type") + 1] == "float32"

    def test_token_never_on_the_command_line(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        assert not any("hf_secret" in a for a in _command())

    def test_resume_and_no_align(self):
        cmd = _command(resume=True, no_align=True, diarize=False)
        assert "--resume" in cmd and "--no-align" in cmd and "--diarize" not in cmd


def _fake_whisperx(tmp_path, body: str) -> list[str]:
    script = tmp_path / "fake_whisperx.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(script)]


class TestInvoke:
    def test_segments_reach_terminal_but_not_the_log(
        self, tmp_path, caplog, capsys, monkeypatch
    ):
        monkeypatch.setattr(transcribe.sys.stdout, "isatty", lambda: True)
        cmd = _fake_whisperx(
            tmp_path,
            """
            import sys
            print("Detected language: de (0.98)")
            print("Transcript: [0.0 --> 2.5] Mein Name ist geheim")
            print("Performing alignment...", file=sys.stderr)
            """,
        )
        with caplog.at_level(logging.INFO, logger="audio_to_insight.transcribe"):
            ok, _, _ = transcribe._invoke(cmd, timeout=60)
        assert ok
        assert "Mein Name ist geheim" in capsys.readouterr().out
        assert "Mein Name ist geheim" not in caplog.text
        assert "Detected language: de" in caplog.text
        assert "Performing alignment" in caplog.text

    def test_segments_not_printed_without_a_terminal(
        self, tmp_path, capsys, monkeypatch
    ):
        monkeypatch.setattr(transcribe.sys.stdout, "isatty", lambda: False)
        cmd = _fake_whisperx(tmp_path, 'print("Transcript: [0.0 --> 1.0] geheim")')
        ok, _, _ = transcribe._invoke(cmd, timeout=60)
        assert ok
        assert "geheim" not in capsys.readouterr().out

    def test_progress_is_thinned_to_every_five_percent(self, tmp_path, caplog):
        cmd = _fake_whisperx(
            tmp_path,
            """
            for i in range(1, 101):
                print(f"Progress: {i:.2f}%...")
            """,
        )
        with caplog.at_level(logging.INFO, logger="audio_to_insight.transcribe"):
            ok, _, _ = transcribe._invoke(cmd, timeout=60)
        assert ok
        progress = [r for r in caplog.records if "Progress:" in r.getMessage()]
        assert 20 <= len(progress) <= 21

    def test_gradient_checkpointing_warning_collapsed(self, tmp_path, caplog):
        cmd = _fake_whisperx(
            tmp_path,
            """
            print("/x/transformers/configuration_utils.py:335: UserWarning: Passing "
                  "`gradient_checkpointing` to a config initialization is deprecated "
                  "and will be removed in v5 Transformers. Using "
                  "`model.gradient_checkpointing_enable()` instead, or if you are")
            print("using the Trainer API, pass `gradient_checkpointing=True` in your "
                  "TrainingArguments.")
            print("  warnings.warn(")
            print("Aligning segments")
            """,
        )
        with caplog.at_level(logging.INFO, logger="audio_to_insight.transcribe"):
            ok, _, _ = transcribe._invoke(cmd, timeout=60)
        assert ok
        messages = [r.getMessage() for r in caplog.records]
        assert messages.count(f"  whisperx: {transcribe.CHECKPOINTING_NOTE}") == 1
        assert not any("Trainer" in m or "v5" in m for m in messages)
        assert "  whisperx: Aligning segments" in messages

    def test_whispermlx_progress_bars_are_dropped(self, tmp_path, caplog):
        """whispermlx's tqdm bar, one update per chunk, with its messages
        glued to the end of a bar (as seen in the owner's log, 2026-10-09)."""
        cmd = _fake_whisperx(
            tmp_path,
            r"""
            import sys
            bar = "Transcribing: {p:3d}%|{b:<10}| {i}/61 [00:05<05:53,  5.89s/seg]"
            sys.stdout.write("\r" + bar.format(p=0, b="", i=0) + "Detected language: Arabic\n")
            for i in range(1, 62):
                p = int(i * 100 / 61)
                sys.stdout.write("\r" + bar.format(p=p, b="#" * (p // 10), i=i) + "\n")
                sys.stdout.write("\r" + bar.format(p=p, b="#" * (p // 10), i=i)
                                 + f"Progress: {i * 100 / 61:.2f}%...\n")
            sys.stdout.write("\r" + bar.format(p=100, b="#" * 10, i=61)
                             + "Transcript: [0.0 --> 1.0] geheim\n")
            """,
        )
        with caplog.at_level(logging.INFO, logger="audio_to_insight.transcribe"):
            ok, _, _ = transcribe._invoke(cmd, timeout=60)
        assert ok
        messages = [r.getMessage() for r in caplog.records]
        assert not any("seg/s" in m or "s/seg" in m or "%|" in m for m in messages)
        assert "  whisperx: Detected language: Arabic" in messages
        progress = [m for m in messages if "Progress:" in m]
        assert 20 <= len(progress) <= 21
        # A transcript line glued to a bar is still never logged.
        assert not any("geheim" in m for m in messages)

    def test_torchcodec_warning_collapsed_to_one_line(self, tmp_path, caplog):
        cmd = _fake_whisperx(
            tmp_path,
            """
            print("/x/pyannote/audio/core/io.py:48: UserWarning:")
            print("torchcodec is not installed correctly so built-in audio decoding")
            print("FFmpeg version 7: dlopen(libtorchcodec_core7.dylib): not loaded")
            print("[end of libtorchcodec loading traceback].")
            print("2026-10-08 16:45:10 - whisperx.transcribe - INFO - Performing VAD")
            print("/x/transformers/configuration_utils.py:335: UserWarning: old")
            print("warnings.warn(")
            print("Lightning automatically upgraded your loaded checkpoint from "
                  "v1.5.4 to v2.6.6. To apply the upgrade run python -m x")
            """,
        )
        with caplog.at_level(logging.INFO, logger="audio_to_insight.transcribe"):
            ok, _, _ = transcribe._invoke(cmd, timeout=60)
        assert ok
        text = caplog.text
        assert text.count(transcribe.TORCHCODEC_NOTE) == 1
        assert "dlopen" not in text and "io.py:48" not in text
        assert "whisperx: whisperx.transcribe - INFO - Performing VAD" in text
        assert "warnings.warn(" not in text
        assert "configuration_utils.py:335: UserWarning: old" in text
        assert transcribe.LIGHTNING_NOTE in text
        assert "upgrade_checkpoint" not in text and "python -m x" not in text

    def test_failure_returns_the_last_lines(self, tmp_path):
        cmd = _fake_whisperx(
            tmp_path,
            """
            import sys
            print("Loading model")
            print("RuntimeError: something broke", file=sys.stderr)
            sys.exit(1)
            """,
        )
        ok, message, _ = transcribe._invoke(cmd, timeout=60)
        assert not ok
        assert "exited with status 1" in message
        assert "RuntimeError: something broke" in message

    def test_timeout_kills_the_run(self, tmp_path):
        cmd = _fake_whisperx(
            tmp_path,
            """
            import time
            print("Loading model", flush=True)
            time.sleep(30)
            """,
        )
        ok, message, _ = transcribe._invoke(cmd, timeout=1)
        assert not ok
        assert "timeout" in message


class TestThreadsSetting:
    def test_native_zero_means_whisperx_default(self, monkeypatch):
        monkeypatch.setenv("AUDIO_TO_INSIGHT_THREADS", "0")
        assert config._threads({"threads": 4}) is None

    def test_native_number_wins(self, monkeypatch):
        monkeypatch.setenv("AUDIO_TO_INSIGHT_THREADS", "6")
        assert config._threads({"threads": 4}) == 6

    def test_omp_cap_is_not_read(self, monkeypatch):
        # The retired Docker thread cap must not leak into a Mac run.
        monkeypatch.delenv("AUDIO_TO_INSIGHT_THREADS", raising=False)
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        assert config._threads({}) is None

    def test_config_value_otherwise(self, monkeypatch):
        monkeypatch.delenv("AUDIO_TO_INSIGHT_THREADS", raising=False)
        assert config._threads({"threads": 2}) == 2
        assert config._threads({}) is None


class TestStages:
    def test_stage_lines_are_tracked(self, tmp_path, caplog):
        cmd = _fake_whisperx(
            tmp_path,
            """
            import sys
            print("STAGE transcription")
            print("STAGE diarization", flush=True)
            sys.exit(-9 % 256)
            """,
        )
        with caplog.at_level(logging.INFO, logger="audio_to_insight.transcribe"):
            ok, _, stage = transcribe._invoke(cmd, timeout=60)
        assert not ok and stage == "diarization"
        assert "stage: transcription" in caplog.text


def _fake_run(monkeypatch, tmp_path, outcomes, report):
    """transcribe.run with the runner faked: `outcomes` is one (ok, stage) per
    call; the last successful call writes the JSON and the stage report."""
    calls = []
    monkeypatch.setattr(transcribe, "audio_duration", lambda p: 10.0)

    def invoke(cmd, timeout):
        calls.append(cmd)
        ok, stage = outcomes[len(calls) - 1]
        if ok:
            (tmp_path / "a.json").write_text(
                '{"language": "ar", "segments": [{"text": "x", "speaker": "S1"}]}',
                encoding="utf-8",
            )
            import json

            (tmp_path / ".stages.json").write_text(json.dumps(report), encoding="utf-8")
            return True, "", stage
        return False, "whisperx was killed (exit -9): out of memory", stage

    monkeypatch.setattr(transcribe, "_invoke", invoke)
    return calls


class TestRun:
    REPORT: ClassVar = {
        "stage_seconds": {"transcription": 5.0, "alignment": 1.0, "diarization": 2.0},
        "language": "ar",
        "aligned": True,
        "diarized": True,
        "skipped": [],
        "peak_rss_mb": 6100.5,
        "versions": {"whisperx": "3.8.6"},
    }

    def test_success_reads_the_stage_report(self, monkeypatch, tmp_path):
        calls = _fake_run(monkeypatch, tmp_path, [(True, "writing")], self.REPORT)
        result = transcribe.run(tmp_path / "a.m4a", tmp_path)
        assert len(calls) == 1
        assert result.language == "ar"
        assert result.stage_seconds["diarization"] == 2.0
        assert result.peak_rss_mb == 6100.5
        assert result.versions == {"whisperx": "3.8.6"}
        assert result.fallback_reason is None

    def test_death_in_diarization_resumes_without_it(self, monkeypatch, tmp_path):
        report = {**self.REPORT, "diarized": False}
        calls = _fake_run(
            monkeypatch, tmp_path, [(False, "diarization"), (True, "writing")], report
        )
        result = transcribe.run(tmp_path / "a.m4a", tmp_path)
        assert len(calls) == 2  # one resume, no second transcription from scratch
        assert "--resume" in calls[1] and "--diarize" not in calls[1]
        assert not result.diarized
        assert "diarization skipped" in result.fallback_reason

    def test_death_in_alignment_resumes_without_it(self, monkeypatch, tmp_path):
        report = {**self.REPORT, "aligned": False}
        calls = _fake_run(
            monkeypatch, tmp_path, [(False, "alignment"), (True, "writing")], report
        )
        result = transcribe.run(tmp_path / "a.m4a", tmp_path)
        assert "--no-align" in calls[1] and "--resume" in calls[1]
        assert not result.aligned

    def test_death_in_transcription_fails_without_retry(self, monkeypatch, tmp_path):
        import pytest

        calls = _fake_run(monkeypatch, tmp_path, [(False, "transcription")], {})
        with pytest.raises(transcribe.TranscriptionError, match="transcription"):
            transcribe.run(tmp_path / "a.m4a", tmp_path)
        assert len(calls) == 1

    def test_language_without_alignment_model_skips_alignment(
        self, monkeypatch, tmp_path
    ):
        calls = _fake_run(monkeypatch, tmp_path, [(True, "writing")], self.REPORT)
        transcribe.run(
            tmp_path / "a.m4a",
            tmp_path,
            language="gn",
            languages_without_alignment=["gn"],
        )
        assert "--no-align" in calls[0]


class TestNoContentInLogs:
    def test_alignment_warning_quote_is_withheld(self, tmp_path, caplog):
        cmd = _fake_whisperx(
            tmp_path,
            """
            print('whisperx.alignment - WARNING - Failed to align segment '
                  '("Mein Name ist Maria"): backtrack failed, resorting to original')
            """,
        )
        with caplog.at_level(logging.INFO, logger="audio_to_insight.transcribe"):
            ok, _, _ = transcribe._invoke(cmd, timeout=60)
        assert ok
        assert "Maria" not in caplog.text
        assert "Failed to align segment (text withheld)" in caplog.text

    def test_error_tail_is_not_crowded_out_by_progress(self, tmp_path):
        cmd = _fake_whisperx(
            tmp_path,
            """
            import sys
            print("RuntimeError: the real reason")
            for i in range(100):
                print(f"Progress: {i}.00%...")
            sys.exit(1)
            """,
        )
        ok, message, _ = transcribe._invoke(cmd, timeout=60)
        assert not ok and "the real reason" in message


class TestDiarizeDevice:
    def test_defaults_to_the_apple_gpu(self, monkeypatch):
        monkeypatch.delenv("AUDIO_TO_INSIGHT_DIARIZE_DEVICE", raising=False)
        assert config._diarize_device({}) == "mps"

    def test_config_and_env_win(self, monkeypatch):
        monkeypatch.delenv("AUDIO_TO_INSIGHT_DIARIZE_DEVICE", raising=False)
        assert config._diarize_device({"diarize_device": "CPU"}) == "cpu"
        monkeypatch.setenv("AUDIO_TO_INSIGHT_DIARIZE_DEVICE", "cpu")
        assert config._diarize_device({"diarize_device": "mps"}) == "cpu"


class TestChunkSize:
    def test_passed_to_the_runner(self):
        cmd = _command(chunk_size=10)
        assert cmd[cmd.index("--chunk-size") + 1] == "10"

    def test_default_is_whisperx_30(self):
        cmd = _command()
        assert cmd[cmd.index("--chunk-size") + 1] == "30"

    def test_config_env_wins_and_bounds_hold(self, monkeypatch):
        import pytest

        monkeypatch.delenv("AUDIO_TO_INSIGHT_CHUNK_SIZE", raising=False)
        assert config._chunk_size({}) == 30
        assert config._chunk_size({"chunk_size": 15}) == 15
        monkeypatch.setenv("AUDIO_TO_INSIGHT_CHUNK_SIZE", "10")
        assert config._chunk_size({"chunk_size": 15}) == 10
        for bad in ("4", "31", "ten"):
            monkeypatch.setenv("AUDIO_TO_INSIGHT_CHUNK_SIZE", bad)
            with pytest.raises(config.ConfigError):
                config._chunk_size({})

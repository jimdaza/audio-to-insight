"""Tests for benchmark logging.

This is thesis data, so the schema matters as much as the mechanics. A missing
field discovered a year in means a year of unusable rows.
"""

from __future__ import annotations

import json

from audio_to_insight import bench

COMMON = {
    "source_file": "ID1/REC001.m4a",
    "participant_id": "ID1",
    "stage_seconds": {"full": 5400.0},
    "model": "large-v3",
    "compute_type": "int8",
    "batch_size": 8,
    "language": "de",
    "diarized": True,
    "aligned": True,
    "n_segments": 412,
    "n_speakers": 2,
}


class TestRealTimeFactor:
    def test_computed_correctly(self, tmp_path):
        row = bench.record(
            tmp_path / "b.jsonl", audio_seconds=3600.0, wall_seconds=7200.0, **COMMON
        )
        assert row["real_time_factor"] == 2.0

    def test_zero_duration_does_not_divide_by_zero(self, tmp_path):
        row = bench.record(
            tmp_path / "b.jsonl", audio_seconds=0.0, wall_seconds=10.0, **COMMON
        )
        assert row["real_time_factor"] is None


class TestSchema:
    def test_hardware_context_is_always_present(self, tmp_path):
        # Two machines with different core counts are two experimental
        # conditions. Omitting this makes rows incomparable.
        row = bench.record(
            tmp_path / "b.jsonl", audio_seconds=100.0, wall_seconds=200.0, **COMMON
        )
        for key in ("host", "platform", "machine", "cpu_count"):
            assert key in row, f"{key} missing from the benchmark row"

    def test_provenance_fields_present(self, tmp_path):
        row = bench.record(
            tmp_path / "b.jsonl", audio_seconds=100.0, wall_seconds=200.0, **COMMON
        )
        for key in ("git_sha", "git_tag", "model", "compute_type"):
            assert key in row

    def test_rows_are_valid_jsonl(self, tmp_path):
        path = tmp_path / "b.jsonl"
        for _ in range(3):
            bench.record(path, audio_seconds=60.0, wall_seconds=90.0, **COMMON)
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 3
        for line in lines:
            json.loads(line)

    def test_ascii_only_output(self, tmp_path):
        # The project convention; also keeps the file safe to parse anywhere.
        path = tmp_path / "b.jsonl"
        kwargs = dict(COMMON)
        kwargs["source_file"] = "ID1/entrevista_Medellin.m4a"
        bench.record(path, audio_seconds=60.0, wall_seconds=90.0, **kwargs)
        path.read_text(encoding="ascii")  # raises if non-ascii got through


class TestFailureRows:
    def test_errors_are_recorded_not_swallowed(self, tmp_path):
        path = tmp_path / "b.jsonl"
        row = bench.record(
            path,
            audio_seconds=0.0,
            wall_seconds=12.0,
            error="whisperx exited 1",
            **{
                **COMMON,
                "diarized": False,
                "aligned": False,
                "n_segments": 0,
                "n_speakers": 0,
            },
        )
        assert row["error"] == "whisperx exited 1"

    def test_benchmark_failure_never_raises(self, tmp_path):
        # A logging problem must not kill a six-hour transcription.
        unwritable = tmp_path / "nope" / "deep"
        unwritable.mkdir(parents=True)
        unwritable.chmod(0o500)
        try:
            bench.record(
                unwritable / "b.jsonl",
                audio_seconds=10.0,
                wall_seconds=20.0,
                **COMMON,
            )
        finally:
            unwritable.chmod(0o700)


class TestSummary:
    def test_empty_file(self, tmp_path):
        assert bench.summarize(tmp_path / "missing.jsonl") == {"rows": 0}

    def test_aggregates_exclude_failures(self, tmp_path):
        path = tmp_path / "b.jsonl"
        bench.record(path, audio_seconds=3600.0, wall_seconds=3600.0, **COMMON)
        bench.record(path, audio_seconds=3600.0, wall_seconds=10800.0, **COMMON)
        bench.record(path, audio_seconds=0.0, wall_seconds=5.0, error="boom", **COMMON)

        summary = bench.summarize(path)
        assert summary["rows"] == 3
        assert summary["succeeded"] == 2
        assert summary["failed"] == 1
        assert summary["total_audio_hours"] == 2.0
        assert summary["median_real_time_factor"] == 2.0

    def test_runtimes_are_never_pooled(self, tmp_path, monkeypatch):
        path = tmp_path / "b.jsonl"
        monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "docker")
        bench.record(path, audio_seconds=60.0, wall_seconds=600.0, **COMMON)
        monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "native-macos")
        bench.record(
            path,
            audio_seconds=60.0,
            wall_seconds=120.0,
            peak_rss_mb=7000.0,
            **{**COMMON, "stage_seconds": {"diarization": 90.0}},
        )
        summary = bench.summarize(path)
        assert summary["rows"] == 2
        docker = "docker / whisperx / large-v3 / int8 / beam 5"
        mac = "native-macos / whisperx / large-v3 / int8 / beam 5"
        assert set(summary["by_setup"]) == {docker, mac}
        native = summary["by_setup"][mac]
        assert native["median_real_time_factor"] == 2.0
        assert native["median_stage_seconds"] == {"diarization": 90.0}
        assert native["peak_memory_mb_max"] == 7000.0


def test_resumed_rows_are_left_out_of_timings(tmp_path):
    path = tmp_path / "b.jsonl"
    bench.record(path, audio_seconds=60.0, wall_seconds=120.0, **COMMON)
    bench.record(
        path,
        audio_seconds=60.0,
        wall_seconds=10.0,
        reused_stages=["transcription"],
        **COMMON,
    )
    summary = bench.summarize(path)
    assert summary["succeeded"] == 2
    assert summary["resumed_left_out_of_timings"] == 1
    assert summary["median_real_time_factor"] == 2.0


class TestTimingLine:
    def test_full_row(self):
        line = bench.timing_line(
            {
                "audio_seconds": 2538.0,
                "wall_seconds": 1086.0,
                "real_time_factor": 0.428,
                "stage_seconds": {
                    "transcription": 812.4,
                    "alignment": 95.0,
                    "diarization": 140.2,
                },
                "diarize_device": "mps",
                "reused_stages": [],
            }
        )
        assert line == (
            "42.3 min audio in 18.1 min (0.43x real time); transcription 812 s, "
            "alignment 95 s, diarization 140 s (mps)"
        )

    def test_reused_and_sparse_rows(self):
        line = bench.timing_line(
            {
                "audio_seconds": 60.0,
                "wall_seconds": 30.0,
                "real_time_factor": 0.5,
                "stage_seconds": {"alignment": 5.0},
                "reused_stages": ["transcription"],
            }
        )
        assert line.endswith("reused from a saved checkpoint: transcription")
        assert bench.timing_line({}) == "0.0 min audio in 0.0 min"

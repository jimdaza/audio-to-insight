"""What a machine keeps locally, and getting rid of it.

No audio or transcript may linger after a crash; logs must not grow for
ever; a finished, unshared project can be forgotten on this machine.
"""

from __future__ import annotations

import json
import logging.handlers
import os
import time

from audio_to_insight import housekeeping, pipeline, state

HOUR = 3600


def _age(path, hours):
    old = time.time() - hours * HOUR
    for p in [path, *path.rglob("*")]:
        os.utime(p, (old, old))


def _recording(staging, project="Pilot", pid="ID1", stem="REC001"):
    d = staging / project / pid / stem
    d.mkdir(parents=True)
    return d


def _complete(d):
    state.mark_complete(
        d,
        source_file="ID1/REC001.m4a",
        outputs=[],
        model="large-v3",
        compute_type="float32",
        language="de",
        duration_seconds=1.0,
        wall_seconds=1.0,
        uploaded=True,
    )


class TestCleanStaging:
    def test_crash_leftovers_are_removed(self, tmp_path):
        d = _recording(tmp_path)
        (d / "REC001.m4a").write_bytes(b"audio")
        (d / "REC001.json").write_text("{}")
        _age(d, housekeeping.STALE_HOURS + 1)
        removed = housekeeping.clean_staging(tmp_path)
        assert {p.name for p in removed} == {"REC001.m4a", "REC001.json"}
        assert not d.exists()

    def test_completion_record_is_kept(self, tmp_path):
        d = _recording(tmp_path)
        _complete(d)
        (d / "REC001.m4a").write_bytes(b"audio")
        _age(d, housekeeping.STALE_HOURS + 1)
        housekeeping.clean_staging(tmp_path)
        assert [p.name for p in d.iterdir()] == [state.SENTINEL_NAME]

    def test_provisional_record_is_removed_so_it_is_redone(self, tmp_path):
        d = _recording(tmp_path)
        state.mark_complete(
            d,
            source_file="ID1/REC001.m4a",
            outputs=[],
            model="large-v3",
            compute_type="float32",
            language=None,
            duration_seconds=None,
            wall_seconds=None,
            uploaded=False,
        )
        _age(d, housekeeping.STALE_HOURS + 1)
        housekeeping.clean_staging(tmp_path)
        assert not d.exists()

    def test_transcript_waiting_to_upload_is_kept(self, tmp_path):
        d = _recording(tmp_path)
        (d / "REC001.m4a").write_bytes(b"audio")
        (d / "REC001.json").write_text("{}")
        state.mark_complete(
            d,
            source_file="ID1/REC001.m4a",
            outputs=["REC001.m4a", "REC001.json"],
            model="large-v3",
            compute_type="float32",
            language="de",
            duration_seconds=1.0,
            wall_seconds=1.0,
            uploaded=False,
            extra={"audio_file": "REC001.m4a"},
        )
        _age(d, housekeeping.STALE_HOURS + 1)
        assert housekeeping.clean_staging(tmp_path) == []
        assert (d / "REC001.json").exists()

    def test_recent_work_is_left_alone(self, tmp_path):
        d = _recording(tmp_path)
        (d / "REC001.m4a").write_bytes(b"audio")  # another run may be using it
        assert housekeeping.clean_staging(tmp_path) == []
        assert (d / "REC001.m4a").exists()

    def test_dry_run_removes_nothing(self, tmp_path):
        d = _recording(tmp_path)
        (d / "REC001.m4a").write_bytes(b"audio")
        _age(d, housekeeping.STALE_HOURS + 1)
        assert housekeeping.clean_staging(tmp_path, dry_run=True)
        assert (d / "REC001.m4a").exists()

    def test_missing_staging_is_fine(self, tmp_path):
        assert housekeeping.clean_staging(tmp_path / "nope") == []


def test_log_file_is_size_capped(tmp_path):
    class C:
        log_path = tmp_path / "pipeline.log"

    root = logging.getLogger()
    before = list(root.handlers)
    try:
        pipeline._setup_file_logging(C)
        added = [h for h in root.handlers if h not in before]
        assert len(added) == 1
        handler = added[0]
        assert isinstance(handler, logging.handlers.RotatingFileHandler)
        assert handler.maxBytes == housekeeping.LOG_MAX_BYTES
        assert handler.backupCount == housekeeping.LOG_BACKUPS
    finally:
        for h in root.handlers:
            if h not in before:
                root.removeHandler(h)
                h.close()


class TestForgetProject:
    def _setup(self, tmp_path):
        staging, logs = tmp_path / "staging", tmp_path / "logs"
        _complete(_recording(staging, "Pilot_Test"))
        _complete(_recording(staging, "Other"))
        logs.mkdir()
        (logs / "pipeline.log").write_text(
            "a Done: Pilot Test: ID1/REC001.m4a\n"
            "b Transcribed /data/staging/Pilot_Test/ID1/REC001/REC001.m4a\n"
            "c Done: Other: ID1/REC001.m4a\n"
            "d Run complete\n"
        )
        (logs / "pipeline.log.1").write_text(
            "e Downloaded nc:Pilot Test/Recordings/x\n"
        )
        bench = tmp_path / "bench.jsonl"
        bench.write_text(
            json.dumps({"project": "Pilot Test", "wall_seconds": 1})
            + "\n"
            + json.dumps({"project": "Other", "wall_seconds": 2})
            + "\n"
        )
        return staging, logs, bench

    def test_without_confirm_nothing_changes(self, tmp_path):
        staging, logs, bench = self._setup(tmp_path)
        before = (logs / "pipeline.log").read_text()
        report = housekeeping.forget_project(
            "Pilot Test", "Pilot_Test", staging, logs, bench, drop_bench=True
        )
        assert report == {"staging_files": 1, "log_lines": 3, "bench_rows": 1}
        assert (staging / "Pilot_Test").exists()
        assert (logs / "pipeline.log").read_text() == before
        assert len(bench.read_text().splitlines()) == 2

    def test_confirm_removes_records_and_log_lines_keeps_bench(self, tmp_path):
        staging, logs, bench = self._setup(tmp_path)
        report = housekeeping.forget_project(
            "Pilot Test", "Pilot_Test", staging, logs, bench, confirm=True
        )
        assert report["staging_files"] == 1 and report["log_lines"] == 3
        assert not (staging / "Pilot_Test").exists()
        assert (staging / "Other").exists()
        assert (logs / "pipeline.log").read_text() == (
            "c Done: Other: ID1/REC001.m4a\nd Run complete\n"
        )
        assert (logs / "pipeline.log.1").read_text() == ""
        assert len(bench.read_text().splitlines()) == 2  # thesis data kept

    def test_a_name_inside_another_name_is_left_alone(self, tmp_path):
        staging, logs, bench = self._setup(tmp_path)
        (logs / "pipeline.log").write_text(
            "a Done: Study: ID1/R.m4a\n"
            "b Done: Study 2: ID1/R.m4a\n"
            "c Done: Pilot Study: ID1/R.m4a\n",
            encoding="utf-8",
        )
        housekeeping.forget_project(
            "Study", "Study", staging, logs, bench, confirm=True
        )
        assert (logs / "pipeline.log").read_text() == (
            "b Done: Study 2: ID1/R.m4a\nc Done: Pilot Study: ID1/R.m4a\n"
        )

    def test_drop_bench_removes_only_that_project(self, tmp_path):
        staging, logs, bench = self._setup(tmp_path)
        housekeeping.forget_project(
            "Pilot Test",
            "Pilot_Test",
            staging,
            logs,
            bench,
            drop_bench=True,
            confirm=True,
        )
        rows = [json.loads(line) for line in bench.read_text().splitlines()]
        assert rows == [{"project": "Other", "wall_seconds": 2}]


def test_exit_codes_are_explained():
    from audio_to_insight.transcribe import describe_exit

    assert "out of memory" in describe_exit(-9)
    assert "out of memory" in describe_exit(137)
    assert "signal 15" in describe_exit(-15)
    assert "status 1" in describe_exit(1)


def test_failure_gist_names_the_real_cause():
    from audio_to_insight.transcribe import _gist

    killed = (
        "whisperx was killed (exit -9): almost certainly out of memory.\nINFO quirks"
    )
    assert _gist(killed).startswith("whisperx was killed (exit -9)")
    crashed = (
        "whisperx exited with status 1\nTraceback (most recent call last):\n"
        "ValueError: No default align-model for language: gn"
    )
    assert _gist(crashed) == (
        "whisperx exited with status 1; ValueError: No default align-model for language: gn"
    )
    assert _gist("") == "no error output"

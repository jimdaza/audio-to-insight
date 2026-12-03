"""Speed work from the 2026-10-16 audit (step 2): less repeated work per
recording, with the same results.

  - A finished recording costs one listing (AI_Backup); Working_On is listed
    only when needed.
  - The recording is decoded once; language ID and every engine read that
    16 kHz copy, which never reaches Nextcloud.
  - One time budget per recording, kept under the lock note's age limit.
"""

from __future__ import annotations

import json

from test_engine_families import _engine_ran, _uploaded_names
from test_no_overwrite import BACKUP, WORKING, entry, run, world  # noqa: F401

from audio_to_insight import bench, nextcloud, pipeline, state, transcribe

W = state.marker_name("w")


def _count_listings(w, monkeypatch):
    listed: list[str] = []
    inner = nextcloud.list_files

    def list_files(d):
        listed.append(d)
        return inner(d)

    monkeypatch.setattr(nextcloud, "list_files", list_files)
    return listed


def test_a_finished_recording_costs_one_listing(world, monkeypatch):  # noqa: F811
    world.folders[BACKUP] = {W: entry()}
    listed = _count_listings(world, monkeypatch)
    assert run(world) == pipeline.ALREADY_DONE
    assert listed == [BACKUP]  # Working_On (and its audio copy) not touched


def test_a_dry_run_still_plans_working_on(world, monkeypatch):  # noqa: F811
    listed = _count_listings(world, monkeypatch)
    assert run(world, dry_run=True) == pipeline.WOULD_PROCESS
    assert listed == [BACKUP, WORKING]


def test_decoded_once_and_never_uploaded(world, monkeypatch):  # noqa: F811
    asked = {}

    def pcm_copy(audio, work_dir):
        pcm = work_dir / transcribe.PCM_NAME
        pcm.write_bytes(b"pcm")
        return pcm

    monkeypatch.setattr(transcribe, "pcm_copy", pcm_copy)
    _engine_ran(monkeypatch, "whispermlx")
    inner = transcribe.run

    def transcribed(audio, out, **kwargs):
        asked.update(kwargs)
        return inner(audio, out, **kwargs)

    monkeypatch.setattr(transcribe, "run", transcribed)
    names = _uploaded_names(world, monkeypatch)
    assert run(world) == pipeline.DONE_NOW
    assert asked["pcm"].name == transcribe.PCM_NAME
    assert transcribe.PCM_NAME not in names
    (row,) = [json.loads(x) for x in world.config.bench_path.read_text().splitlines()]
    assert "decode" in row["stage_seconds"]
    assert "decoded once" in bench.setup(row)


def _budgets(monkeypatch, tmp_path, duration):
    """The timeout each runner call gets."""
    given: list[int] = []

    def invoke(cmd, timeout):
        given.append(timeout)
        return False, "stopped", None

    monkeypatch.setattr(transcribe, "audio_duration", lambda a: duration)
    monkeypatch.setattr(transcribe, "_invoke", invoke)
    try:
        transcribe.run(tmp_path / "a.m4a", tmp_path / "out")
    except transcribe.TranscriptionError:
        pass
    return given


def test_budget_stays_under_the_lock_age(monkeypatch, tmp_path):
    assert transcribe.MAX_BUDGET < state.LOCK_STALE_HOURS * 3600
    (long,) = _budgets(monkeypatch, tmp_path, duration=10 * 3600)  # 20x would be 200 h
    assert long <= transcribe.MAX_BUDGET
    (unknown,) = _budgets(monkeypatch, tmp_path, duration=0.0)  # ffprobe failed
    assert unknown > 1800  # not the floor that cut long CPU runs short
    (short,) = _budgets(monkeypatch, tmp_path, duration=60.0)
    assert 1700 < short <= 1800


def test_transfers_get_time_by_size():
    assert nextcloud.transfer_timeout(None) == 1800
    assert nextcloud.transfer_timeout(100 * 1024**2) == 1800
    two_gb = nextcloud.transfer_timeout(2 * 1024**3)
    assert two_gb > 2 * 3600  # enough for 2 GB at 256 KB/s

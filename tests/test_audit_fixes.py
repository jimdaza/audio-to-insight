"""Fixes from the 2026-10-16 audit: each test fails on the code before it.

- Two recordings that would share one output folder (REC001.m4a and
  REC001.wav) are both refused instead of the second counting as done.
- A transcript waiting to upload completes only its own recording.
- A recording in a subfolder keeps its engine suffix in AI_Backup.
- One run per Mac; one project's error does not stop the others.
- An outbox entry whose recording vanished is named every run.
- A forced Whisper run skips language ID (owner's decision, 2026-10-16).
- Timing rows after a GPU fallback are not pooled with clean ones.
"""

from __future__ import annotations

import json
import unicodedata

from test_engine_families import _engine_ran, _uploaded_names
from test_no_overwrite import entry, run, world  # noqa: F401 - the fixture

from audio_to_insight import (
    bench,
    language_id,
    nextcloud,
    pipeline,
    state,
)
from audio_to_insight.config import Project

FORMATS = ["m4a", "wav"]


def _entries(*paths):
    return [{"Path": p, "Name": p.rsplit("/", 1)[-1], "Size": 5} for p in paths]


class TestSameName:
    def test_two_formats_of_one_recording_are_both_refused(self):
        ok, issues = state.classify_recordings(
            _entries("ID1/REC001.m4a", "ID1/REC001.WAV", "ID2/REC001.m4a"),
            FORMATS,
        )
        assert [e["Path"] for e in ok] == ["ID2/REC001.m4a"]  # other participant
        assert dict(issues) == {
            "ID1/REC001.WAV": state.ISSUE_SAME_NAME.format("ID1/REC001.m4a"),
            "ID1/REC001.m4a": state.ISSUE_SAME_NAME.format("ID1/REC001.WAV"),
        }

    def test_subfolder_and_flat_name_that_meet(self):
        ok, issues = state.classify_recordings(
            _entries("ID1/s2/REC.m4a", "ID1/s2__REC.m4a"), FORMATS
        )
        assert ok == [] and len(issues) == 2

    def test_case_and_accents_meet_on_a_mac(self):
        composed = unicodedata.normalize("NFC", "ID1/José.m4a")
        decomposed = unicodedata.normalize("NFD", "ID1/josé.wav")
        ok, issues = state.classify_recordings(_entries(composed, decomposed), FORMATS)
        assert ok == [] and len(issues) == 2


def _waiting(w, source_file, project="Study"):
    """An outbox entry in this recording's local folder."""
    out = pipeline.local_output_dir(w.config, w.project, w.remote)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("REC001.wav", "REC001_transcript.w.docx"):
        (out / name).write_bytes(b"x")
    state.mark_complete(
        out,
        source_file=source_file,
        outputs=["REC001.wav", "REC001_transcript.w.docx"],
        model="large-v3",
        compute_type="float16",
        language="de",
        duration_seconds=1.0,
        wall_seconds=1.0,
        uploaded=False,
        extra={"project": project, "audio_file": "REC001.wav", "family": "w"},
    )
    return out


class TestOutbox:
    def test_another_recordings_transcript_is_left_alone(self, world):  # noqa: F811
        out = _waiting(world, "ID1/REC001.wav")
        assert run(world) == pipeline.LOCAL_CLASH
        assert world.calls == []  # nothing downloaded, nothing written
        assert state.pending_upload(out)["source_file"] == "ID1/REC001.wav"

    def test_another_projects_transcript_is_left_alone(self, world):  # noqa: F811
        _waiting(world, "ID1/REC001.m4a", project="Other Study")
        assert run(world) == pipeline.LOCAL_CLASH

    def test_its_own_transcript_is_uploaded(self, world):  # noqa: F811
        _waiting(world, "ID1/REC001.m4a")
        assert run(world) == pipeline.DONE_NOW
        assert [c for c in world.calls if c[0] == "download"] == []


def test_a_recording_in_a_subfolder_keeps_its_engine_suffix(world, monkeypatch):  # noqa: F811
    world.remote = nextcloud.RemoteFile(
        path="nc:Study/Recordings/ID1/s2/REC001.m4a",
        name="s2__REC001.m4a",
        size=5,
        participant_id="ID1",
    )
    base = "nc:Study/Transcriptions"
    world.folders[f"{base}/AI_Backup/ID1/s2__REC001"] = None
    world.folders[f"{base}/Working_On/ID1/s2__REC001"] = None
    _engine_ran(monkeypatch, "whispermlx")
    names = _uploaded_names(world, monkeypatch)
    assert run(world) == pipeline.DONE_NOW
    assert {"REC001.w.json", "REC001.w.srt", "REC001.w.txt"} <= set(names)
    assert not {"REC001.json", "REC001.srt", "REC001.txt"} & set(names)


class _Cfg:
    def __init__(self, tmp_path):
        self.state_dir = tmp_path / "state"
        self.staging_dir = tmp_path / "staging"
        self.nextcloud = type("NC", (), {"remote": "nc"})


def test_one_run_per_mac(tmp_path):
    cfg = _Cfg(tmp_path)
    held = pipeline._hold_run_lock(cfg)
    assert held is not None
    assert pipeline.run_once(cfg) == 1  # stops at once, nothing done
    held.close()
    again = pipeline._hold_run_lock(cfg)
    assert again is not None
    again.close()


def _quiet_run(monkeypatch, projects, run_project):
    monkeypatch.setattr(nextcloud, "use_password_from_env", lambda r: None)
    monkeypatch.setattr(nextcloud, "check_connection", lambda r: None)
    monkeypatch.setattr(pipeline, "discover_projects", lambda c: projects)
    monkeypatch.setattr(pipeline, "run_project", run_project)
    monkeypatch.setattr(nextcloud, "_READ_ONLY", set())


def test_one_projects_error_does_not_stop_the_others(tmp_path, monkeypatch):
    done = []

    def run_project(config, project, dry_run=False, **only):
        if project.name == "Broken":
            raise nextcloud.NextcloudError("503 Service Unavailable")
        done.append(project.name)
        return 1

    _quiet_run(
        monkeypatch,
        [Project(remote="nc", name="Broken"), Project(remote="nc", name="Fine")],
        run_project,
    )
    assert pipeline._run_once(_Cfg(tmp_path)) == 0
    assert done == ["Fine"]


def test_every_projects_recordings_is_protected_before_any_runs(tmp_path, monkeypatch):
    seen = []

    def run_project(config, project, dry_run=False, **only):
        seen.append(nextcloud._is_protected("nc:B/Recordings/ID1/x.m4a"))
        return 0

    _quiet_run(
        monkeypatch,
        [Project(remote="nc", name="A"), Project(remote="nc", name="B")],
        run_project,
    )
    pipeline._run_once(_Cfg(tmp_path))
    assert seen == [True, True]  # B's already while A runs


def test_an_outbox_entry_whose_recording_vanished_is_named(
    tmp_path, monkeypatch, caplog
):
    cfg = _Cfg(tmp_path)
    out = cfg.staging_dir / "Gone" / "ID1" / "REC001"
    out.mkdir(parents=True)
    (out / "REC001.m4a").write_bytes(b"x")
    state.mark_complete(
        out,
        source_file="ID1/REC001.m4a",
        outputs=["REC001.m4a"],
        model="m",
        compute_type="float16",
        language=None,
        duration_seconds=1.0,
        wall_seconds=1.0,
        uploaded=False,
        extra={"project": "Gone", "audio_file": "REC001.m4a"},
    )
    _quiet_run(monkeypatch, [], lambda *a, **k: 0)
    caplog.set_level("WARNING")
    pipeline._run_once(cfg)
    assert "ID1/REC001.m4a (Gone) waits on this computer" in caplog.text
    assert out.exists()  # never deleted automatically


def test_forced_whisper_skips_language_id(world, monkeypatch):  # noqa: F811
    def must_not_run(*a, **k):
        raise AssertionError("language ID ran")

    monkeypatch.setattr(language_id, "run", must_not_run)
    world.config.transcription.force_engine = "whisper"
    _engine_ran(monkeypatch, "whispermlx")
    assert run(world) == pipeline.DONE_NOW
    (row,) = [json.loads(x) for x in world.config.bench_path.read_text().splitlines()]
    assert row["language_id"] is None
    assert "language_id" not in row["stage_seconds"]
    assert "with language ID" not in bench.setup(row)


def test_fallback_rows_are_not_pooled_with_clean_ones():
    clean = {"runtime": "native-macos", "engine": "whisperx", "diarize_device": "mps"}
    after = {**clean, "engine_fallback": "whispermlx failed: x"}
    assert bench.setup(clean) != bench.setup(after)
    assert bench.setup(clean) != bench.setup({**clean, "diarize_device": "cpu"})

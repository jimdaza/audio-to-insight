"""Tests for what the pipeline may and may not write in Nextcloud.

The rules (approved by the project owner):

  - The completion marker (.complete.json in AI_Backup) is the key. Present:
    skip. Absent: transcribe, and the new output replaces AI_Backup.
  - A Working_On DOCX is replaced only if it is byte-identical to the AI_Backup
    copy of the pipeline's previous output. Edited, renamed or moved reviewer
    files are never touched, and then nothing is written to that folder.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from audio_to_insight import nextcloud, pipeline, state, transcribe
from audio_to_insight.config import Config, Project, TranscriptionConfig

S = state.SENTINEL_NAME
DOCX = "REC001_transcript.docx"
# Since engine families (2026-10-09): the marker a Whisper run leaves in
# AI_Backup, and the local and AI_Backup name of its DOCX. Working_On still
# gets the plain DOCX name. The old plain marker S still counts as done.
WMARK = state.marker_name("w")
WDOCX = "REC001_transcript.w.docx"
AUDIO = "REC001.m4a"


def entry(size=100, sha1="aa", is_dir=False):
    return {"Size": size, "IsDir": is_dir, "Hashes": {"sha1": sha1} if sha1 else {}}


class TestDecide:
    def test_nothing_anywhere_is_transcribed(self):
        assert state.decide(None) == state.PROCESS

    def test_marker_in_ai_backup_means_done_on_any_machine(self):
        assert state.decide({"REC001.json", S}) == state.DONE

    def test_files_without_marker_are_transcribed_again(self):
        # A crashed or botched run, or predecessor output: no marker, redo.
        assert state.decide({"REC001.json", DOCX}) == state.PROCESS


class TestIdentical:
    def test_same_size_and_hash(self):
        assert state.identical(entry(), entry())

    def test_different_hash(self):
        assert not state.identical(entry(sha1="aa"), entry(sha1="bb"))

    def test_different_size(self):
        assert not state.identical(entry(size=1), entry(size=2))

    def test_no_hash_is_no_proof(self):
        assert not state.identical(entry(sha1=None), entry(sha1=None))

    def test_missing_side(self):
        assert not state.identical(entry(), None)


class TestWorkingOnPlan:
    def plan(self, wo, backup):
        return state.working_on_plan(wo, backup, DOCX, AUDIO)[0]

    def test_absent_folder_is_fresh(self):
        assert self.plan(None, None) == state.WO_FRESH

    def test_empty_folder_is_fresh(self):
        assert self.plan({}, None) == state.WO_FRESH

    def test_untouched_docx_is_replaced(self):
        wo = {DOCX: entry(), AUDIO: entry(size=9, sha1="cc")}
        assert self.plan(wo, {DOCX: entry()}) == state.WO_REPLACE

    def test_edited_in_place_is_left(self):
        # e.g. the reviewer typed CORRECTED into the title
        wo = {DOCX: entry(size=120, sha1="edited"), AUDIO: entry()}
        assert self.plan(wo, {DOCX: entry()}) == state.WO_LEAVE

    def test_renamed_to_corrected_is_left(self):
        wo = {"REC001_transcript_CORRECTED.docx": entry(), AUDIO: entry()}
        assert self.plan(wo, {DOCX: entry()}) == state.WO_LEAVE

    def test_corrected_copy_next_to_original_is_left(self):
        wo = {DOCX: entry(), "REC001_CORRECTED.docx": entry(), AUDIO: entry()}
        assert self.plan(wo, {DOCX: entry()}) == state.WO_LEAVE

    def test_docx_moved_away_is_left(self):
        assert self.plan({AUDIO: entry()}, {DOCX: entry()}) == state.WO_LEAVE

    def test_no_backup_copy_to_compare_is_left(self):
        assert self.plan({DOCX: entry(), AUDIO: entry()}, None) == state.WO_LEAVE

    def test_unprovable_without_hashes_is_left(self):
        wo = {DOCX: entry(sha1=None), AUDIO: entry()}
        assert self.plan(wo, {DOCX: entry(sha1=None)}) == state.WO_LEAVE

    def test_subfolder_counts_as_reviewer_work(self):
        wo = {DOCX: entry(), "notes": entry(is_dir=True)}
        assert self.plan(wo, {DOCX: entry()}) == state.WO_LEAVE


class TestUploadFlags:
    def _capture(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            nextcloud, "_run", lambda args, timeout=600: calls.append(args)
        )
        return calls

    def test_keep_existing(self, monkeypatch, tmp_path):
        calls = self._capture(monkeypatch)
        nextcloud.upload_file(tmp_path / "a", "nc:P/a", overwrite=False)
        assert calls[0][:2] == ["copyto", "--ignore-existing"]

    def test_replace(self, monkeypatch, tmp_path):
        calls = self._capture(monkeypatch)
        nextcloud.upload_file(tmp_path / "a", "nc:P/a", overwrite=True)
        assert "--ignore-existing" not in calls[0]

    def test_overwrite_must_be_stated(self):
        import inspect

        sig = inspect.signature(nextcloud.upload_file.__wrapped__)
        assert sig.parameters["overwrite"].default is inspect.Parameter.empty
        assert sig.parameters["overwrite"].kind is inspect.Parameter.KEYWORD_ONLY

    def test_ai_backup_excludes_audio_whatever_the_case(self, monkeypatch, tmp_path):
        """AI_Backup never gets the recording: `.WAV` once slipped past `*.wav`."""
        calls = self._capture(monkeypatch)
        for name in ("Test Georgian.WAV", "b.m4a", "c.Mp3", "t.docx", "t.json"):
            (tmp_path / name).write_text("x")
        count = nextcloud.upload_dir(
            tmp_path, "nc:P/B/x", exclude=["*.wav", "*.mp3", "*.m4a"]
        )
        assert "--ignore-case" in calls[0]
        assert count == 2

    def test_never_sync(self, monkeypatch, tmp_path):
        calls = self._capture(monkeypatch)
        nextcloud.upload_dir(tmp_path, "nc:P/B/x")
        nextcloud.upload_file(tmp_path / "a", "nc:P/a", overwrite=True)
        assert all(c[0] != "sync" for c in calls)


class TestListFiles:
    def _fake(self, monkeypatch, returncode, stdout="[]"):
        class R:
            pass

        r = R()
        r.returncode, r.stdout, r.stderr = returncode, stdout, "err"
        monkeypatch.setattr(nextcloud.subprocess, "run", lambda *a, **k: r)

    def test_missing_folder_is_none(self, monkeypatch):
        self._fake(monkeypatch, nextcloud.RCLONE_EXIT_DIR_NOT_FOUND)
        assert nextcloud.list_files("nc:P/B/x") is None

    def test_entries_by_name(self, monkeypatch):
        self._fake(monkeypatch, 0, json.dumps([{"Name": "a.json", "Size": 3}]))
        assert nextcloud.list_files("nc:P/B/x") == {
            "a.json": {"Name": "a.json", "Size": 3}
        }

    def test_other_errors_raise_rather_than_guess(self, monkeypatch):
        self._fake(monkeypatch, 1)
        with pytest.raises(nextcloud.NextcloudError):
            nextcloud.list_files("nc:P/B/x")


# -- process_one end to end, Nextcloud and WhisperX faked -----------------------

BACKUP = "nc:Study/Transcriptions/AI_Backup/ID1/REC001"
WORKING = "nc:Study/Transcriptions/Working_On/ID1/REC001"
LOCK = "nc:Study/Processing/ID1/REC001.m4a.lock"
FAILED = "nc:Study/Processing/ID1/REC001.m4a.failed.json"


class World:
    def __init__(self):
        self.calls: list[tuple] = []
        self.folders: dict[str, dict | None] = {BACKUP: None, WORKING: None}
        self.notes: dict[str, str] = {}
        # What a file there holds, in bytes (nextcloud.remote_size), and what
        # a copy on the server leaves (None: the whole file).
        self.sizes: dict[str, int] = {}
        self.copy_leaves: int | None = None


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World()
    monkeypatch.setattr(nextcloud, "LOCK_SETTLE_SECONDS", 0)
    monkeypatch.setattr(nextcloud, "list_files", lambda d: w.folders[d])
    monkeypatch.setattr(nextcloud, "read_text", lambda p: w.notes.get(p))

    def write_text(p, text):
        w.calls.append(("note", p))
        w.notes[p] = text

    def delete_file(p):
        w.calls.append(("delete", p))
        w.notes.pop(p, None)

    monkeypatch.setattr(nextcloud, "write_text", write_text)
    monkeypatch.setattr(nextcloud, "delete_file", delete_file)

    def download(remote, local_dir, size=None):
        w.calls.append(("download", remote))
        local_dir.mkdir(parents=True, exist_ok=True)
        audio = local_dir / AUDIO
        audio.write_bytes(b"audio")
        return audio

    monkeypatch.setattr(nextcloud, "download", download)
    monkeypatch.setattr(
        nextcloud,
        "upload_dir",
        lambda local, r, exclude=None: w.calls.append(("dir", r)),
    )

    def upload_file(local, r, overwrite):
        w.calls.append(("file", r, overwrite))
        if overwrite or r not in w.sizes:
            w.sizes[r] = local.stat().st_size

    def copy_on_server(src, dst, size=None):
        w.calls.append(("copy", dst, src))
        w.sizes.setdefault(dst, size if w.copy_leaves is None else w.copy_leaves)

    monkeypatch.setattr(nextcloud, "upload_file", upload_file)
    monkeypatch.setattr(nextcloud, "copy_on_server", copy_on_server)
    monkeypatch.setattr(nextcloud, "remote_size", lambda r: w.sizes.get(r))
    monkeypatch.setattr(pipeline, "_SERVER_COPY", {"works": True})

    def fake_transcribe(audio, out, **kwargs):
        json_path = out / "REC001.json"
        json_path.write_text(json.dumps({"segments": []}), encoding="utf-8")
        return transcribe.TranscriptionResult(
            json_path=json_path,
            output_dir=out,
            language="de",
            diarized=True,
            aligned=True,
            n_segments=0,
            n_speakers=0,
            audio_seconds=10.0,
            wall_seconds=1.0,
        )

    monkeypatch.setattr(transcribe, "run", fake_transcribe)

    config = Config.__new__(Config)
    config.data_dir = tmp_path
    config.transcription = TranscriptionConfig()
    config.audio_formats = ["m4a"]
    config.bench_path = tmp_path / "bench.jsonl"
    w.config = config
    w.project = Project(remote="nc", name="Study")
    w.remote = nextcloud.RemoteFile(
        path="nc:Study/Recordings/ID1/REC001.m4a",
        name=AUDIO,
        size=5,
        participant_id="ID1",
    )
    return w


def run(w, dry_run=False):
    return pipeline.process_one(w.config, w.project, w.remote, dry_run=dry_run)


def writes(w):
    return [c for c in w.calls if c[0] in ("file", "dir", "note", "delete", "copy")]


def working_on_writes(w):
    return [c for c in w.calls if c[0] == "file" and c[1].startswith(WORKING)]


class TestProcessOne:
    def test_marker_means_nothing_is_written(self, world):
        world.folders[BACKUP] = {"REC001.json": entry(), S: entry()}
        assert run(world) == pipeline.ALREADY_DONE
        assert world.calls == []

    def test_local_record_alone_never_means_done(self, world):
        """Owner's decision: only the marker in Nextcloud counts. Output
        deleted in Nextcloud is transcribed again, whatever this machine
        remembers."""
        assert run(world) == pipeline.DONE_NOW
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert state.is_complete(out)  # this machine remembers it
        # AI_Backup is still empty (the output was deleted in Nextcloud).
        assert run(world) == pipeline.DONE_NOW
        downloads = [c for c in world.calls if c[0] == "download"]
        assert len(downloads) == 2

    def test_dry_run_writes_nothing(self, world):
        assert run(world, dry_run=True) == pipeline.WOULD_PROCESS
        assert writes(world) == []

    def test_new_recording(self, world):
        assert run(world) == pipeline.DONE_NOW
        assert world.calls[0] == ("note", LOCK)
        assert ("download", world.remote.path) in world.calls
        assert ("dir", BACKUP) in world.calls
        assert ("file", f"{WORKING}/{DOCX}", True) in world.calls
        # The audio copy is copied from Recordings on the server.
        assert ("copy", f"{WORKING}/{AUDIO}", world.remote.path) in world.calls
        uploads = [c for c in world.calls if c[0] in ("file", "dir")]
        assert uploads[-1] == ("file", f"{BACKUP}/{WMARK}", True)
        # The lock note is removed at the end, and nothing else is left.
        assert world.calls[-1] == ("delete", LOCK)
        assert world.notes == {}

    def test_recording_is_only_ever_read(self, world):
        run(world)
        touched = [c for c in writes(world) if "Recordings" in c[1]]
        assert touched == []

    def test_botched_run_replaces_ai_backup_and_untouched_docx(self, world):
        world.folders[BACKUP] = {"REC001.json": entry(), DOCX: entry()}  # no marker
        world.folders[WORKING] = {DOCX: entry(), AUDIO: entry(size=5, sha1="cc")}
        assert run(world) == pipeline.DONE_NOW
        assert ("dir", BACKUP) in world.calls
        assert ("file", f"{WORKING}/{DOCX}", True) in world.calls

    @pytest.mark.parametrize(
        "working",
        [
            {DOCX: entry(size=130, sha1="edited"), AUDIO: entry()},
            {"REC001_transcript_CORRECTED.docx": entry(), AUDIO: entry()},
            {AUDIO: entry()},
        ],
        ids=["edited-in-place", "renamed-corrected", "docx-moved-away"],
    )
    def test_reviewer_work_is_never_touched(self, world, working):
        world.folders[BACKUP] = {"REC001.json": entry(), DOCX: entry()}
        world.folders[WORKING] = working
        assert run(world) == pipeline.DONE_NOW
        assert working_on_writes(world) == []
        assert ("dir", BACKUP) in world.calls
        assert ("file", f"{BACKUP}/{WMARK}", True) in world.calls

    def test_listing_failure_skips_the_recording(self, world, monkeypatch):
        def broken(d):
            raise nextcloud.NextcloudError("timeout")

        monkeypatch.setattr(nextcloud, "list_files", broken)
        assert run(world) == pipeline.UNREADABLE
        assert world.calls == []

    def test_no_participant_data_left_locally(self, world):
        run(world)
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert [p.name for p in out.iterdir()] == [S]


class TestLockNotes:
    def _note(self, host, hours_ago):
        since = pipeline._now() - timedelta(hours=hours_ago)
        return state.lock_note(host, "theirs", since)

    def test_fresh_lock_from_another_machine_is_respected(self, world):
        world.notes[LOCK] = self._note("other-mac", 1)
        assert run(world) == pipeline.IN_PROGRESS
        assert writes(world) == []
        assert LOCK in world.notes  # their note is left alone

    def test_stale_lock_is_taken_over(self, world):
        world.notes[LOCK] = self._note("other-mac", state.LOCK_STALE_HOURS + 1)
        assert run(world) == pipeline.DONE_NOW

    def test_lost_race_backs_off(self, world, monkeypatch):
        real_write = nextcloud.write_text

        def other_machine_wins(p, text):
            real_write(p, text)
            if p == LOCK:
                world.notes[LOCK] = self._note("other-mac", 0)

        monkeypatch.setattr(nextcloud, "write_text", other_machine_wins)
        assert run(world) == pipeline.IN_PROGRESS
        assert ("download", world.remote.path) not in world.calls
        assert LOCK in world.notes  # the winner's note is not removed

    def test_dry_run_reports_lock(self, world):
        world.notes[LOCK] = self._note("other-mac", 1)
        assert run(world, dry_run=True) == pipeline.IN_PROGRESS


class TestFailureNotes:
    def _break(self, monkeypatch):
        def broken(*a, **k):
            raise RuntimeError("whisperx died")

        monkeypatch.setattr(transcribe, "run", broken)

    def test_failure_writes_a_note_and_removes_the_lock(self, world, monkeypatch):
        self._break(monkeypatch)
        assert run(world) == pipeline.FAILED
        note = json.loads(world.notes[FAILED])
        assert note["attempts"] == 1
        assert "whisperx died" in note["last_error"]
        assert LOCK not in world.notes
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert not out.exists()

    def test_attempts_accumulate_then_stop(self, world, monkeypatch):
        self._break(monkeypatch)
        for _ in range(state.MAX_ATTEMPTS):
            assert run(world) == pipeline.FAILED
        assert run(world) == pipeline.NEEDS_ATTENTION
        assert json.loads(world.notes[FAILED])["attempts"] == state.MAX_ATTEMPTS

    def test_success_clears_an_earlier_failure(self, world):
        world.notes[FAILED] = state.failure_note(None, "x", "boom", pipeline._now())
        assert run(world) == pipeline.DONE_NOW
        assert FAILED not in world.notes


class TestSavedTranscriptionSurvivesFailure:
    def test_failure_after_transcription_keeps_only_the_checkpoint(
        self, world, monkeypatch
    ):
        from audio_to_insight import whisperx_runner

        def transcribed_then_failed(audio, out, **kwargs):
            (out / whisperx_runner.ASR_CHECKPOINT).write_text("{}")
            raise transcribe.TranscriptionError("died while writing")

        monkeypatch.setattr(transcribe, "run", transcribed_then_failed)
        assert run(world) == pipeline.FAILED
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert [p.name for p in out.iterdir()] == [whisperx_runner.ASR_CHECKPOINT]


class TestOutbox:
    """A refused upload must never cost the transcription (owner's request)."""

    def _refuse_uploads(self, world, monkeypatch):
        def refused(*args, **kwargs):
            raise nextcloud.NextcloudError("403 Forbidden")

        monkeypatch.setattr(nextcloud, "upload_dir", refused)

    def _transcriptions(self, world):
        return [c for c in world.calls if c[0] == "download"]

    def test_refused_upload_keeps_the_transcript_and_writes_no_failure(
        self, world, monkeypatch
    ):
        self._refuse_uploads(world, monkeypatch)
        assert run(world) == pipeline.WAITING_UPLOAD
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert state.pending_upload(out)
        assert (out / AUDIO).exists() and (out / WDOCX).exists()
        assert FAILED not in world.notes  # not counted as a failed attempt
        assert LOCK not in world.notes

    def test_next_run_uploads_without_transcribing_again(self, world, monkeypatch):
        with monkeypatch.context() as m:
            self._refuse_uploads(world, m)
            run(world)
        assert len(self._transcriptions(world)) == 1
        assert run(world) == pipeline.DONE_NOW
        assert len(self._transcriptions(world)) == 1  # no second transcription
        assert ("file", f"{BACKUP}/{WMARK}", True) in world.calls
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert [p.name for p in out.iterdir()] == [S]
        assert state.is_complete(out)

    def test_dry_run_reports_it_and_writes_nothing(self, world, monkeypatch):
        with monkeypatch.context() as m:
            self._refuse_uploads(world, m)
            run(world)
        before = list(world.calls)
        assert run(world, dry_run=True) == pipeline.WOULD_UPLOAD
        assert world.calls == before

    def test_marker_upload_refused_leaves_nothing_marked_done(self, world, monkeypatch):
        def upload_file(local, remote, overwrite):
            if remote.endswith(WMARK):
                raise nextcloud.NextcloudError("403 Forbidden")
            world.calls.append(("file", remote, overwrite))

        monkeypatch.setattr(nextcloud, "upload_file", upload_file)
        assert run(world) == pipeline.WAITING_UPLOAD
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert not state.is_complete(out)
        assert state.pending_upload(out)

    def test_done_elsewhere_meanwhile_drops_the_local_copy(self, world, monkeypatch):
        with monkeypatch.context() as m:
            self._refuse_uploads(world, m)
            run(world)
        world.folders[BACKUP] = {"REC001.json": entry(), S: entry()}
        assert run(world) == pipeline.ALREADY_DONE
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        assert not out.exists()

    def test_benchmark_row_written_once_at_transcription(self, world, monkeypatch):
        with monkeypatch.context() as m:
            self._refuse_uploads(world, m)
            run(world)
        run(world)
        rows = world.config.bench_path.read_text().splitlines()
        assert len(rows) == 1


class TestNoOlderLayouts:
    def test_a_folder_mapping_in_config_is_refused(self):
        from audio_to_insight.config import ConfigError, _load_nextcloud

        with pytest.raises(ConfigError, match="no longer read"):
            _load_nextcloud(
                {
                    "remote": "nc",
                    "projects": [{"name": "X", "folders": {"translated": "Final"}}],
                },
                Path("c.yaml"),
            )

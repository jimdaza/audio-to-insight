"""Recordings are the gold copy: read, never written, moved or deleted.

The guard sits in nextcloud._run(), which every rclone call goes through, so
it holds whatever any other part of the code does.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from audio_to_insight import nextcloud, state

REC = "nc:Pilot/Recordings"


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.setattr(nextcloud, "_READ_ONLY", set())
    nextcloud.protect_read_only(REC)
    ran = []

    class R:
        returncode, stdout, stderr = 0, "[]", ""

    monkeypatch.setattr(
        nextcloud.subprocess, "run", lambda cmd, **k: ran.append(cmd) or R()
    )
    return ran


@pytest.mark.parametrize(
    "args",
    [
        ["copyto", "/tmp/x.docx", f"{REC}/ID1/x.docx"],
        ["copy", "/tmp/dir", f"{REC}/ID1"],
        ["rcat", f"{REC}/ID1/note.txt"],
        ["moveto", f"{REC}/ID1/a.m4a", "nc:Pilot/Processing/a.m4a"],
        ["move", f"{REC}/ID1", "nc:Elsewhere"],
        ["deletefile", f"{REC}/ID1/a.m4a"],
        ["delete", f"{REC}/ID1"],
        ["purge", REC],
        ["rmdir", f"{REC}/ID1"],
        ["mkdir", f"{REC}/new"],
        ["sync", "/tmp/empty", REC],
        ["touch", f"{REC}/ID1/a.m4a"],
    ],
    ids=lambda a: a[0],
)
def test_any_change_to_recordings_is_refused(guarded, args):
    with pytest.raises(nextcloud.ReadOnlyViolation):
        nextcloud._run(args)
    assert guarded == [], "rclone must not even be started"


@pytest.mark.parametrize(
    "args",
    [
        ["copyto", f"{REC}/ID1/a.m4a", "/local/staging/a.m4a"],  # download
        ["lsjson", "--recursive", REC],
        ["cat", f"{REC}/ID1/a.m4a"],
        ["copyto", "/tmp/x.docx", "nc:Pilot/Transcriptions/Working_On/ID1/x.docx"],
        ["deletefile", "nc:Pilot/Processing/ID1/a.m4a.lock"],
    ],
    ids=["download", "list", "read", "write-elsewhere", "delete-lock"],
)
def test_reading_recordings_and_writing_elsewhere_is_allowed(guarded, args):
    nextcloud._run(args)
    assert len(guarded) == 1


def test_prefix_match_is_by_folder_not_by_text(guarded):
    # "Recordings_old" is a different folder, not under Recordings/
    nextcloud._run(["copyto", "/tmp/x", "nc:Pilot/Recordings_old/x"])
    assert len(guarded) == 1


def test_pipeline_has_no_move_or_claim():
    import inspect

    from audio_to_insight import pipeline

    source = inspect.getsource(pipeline)
    assert "moveto" not in source
    assert "claim(" not in source and "release(" not in source


class TestClassifyRecordings:
    def _e(self, path, size=10):
        return {"Path": path, "Name": path.rsplit("/", 1)[-1], "Size": size}

    def test_sorting(self):
        ok, issues = state.classify_recordings(
            [
                self._e("ID1/REC001.m4a"),
                self._e("ID1/REC002.M4A"),
                self._e("loose.m4a"),
                self._e("ID2/empty.wav", size=0),
                self._e("ID3/notes.pdf"),
                self._e("ID4/session/deep.m4a"),
                self._e("ID1/.DS_Store"),
                self._e("ID5/noextension"),
                self._e("README.txt"),  # template instructions: ignored
                self._e("ID6/Readme.md"),  # any README: ignored
                self._e("ID7/Thumbs.db"),  # system file: ignored
                self._e("ID8/readme_notes.docx"),  # not a README name: reported
            ],
            ["m4a", "wav"],
        )
        assert [e["Path"] for e in ok] == [
            "ID1/REC001.m4a",
            "ID1/REC002.M4A",
            "ID4/session/deep.m4a",
            "loose.m4a",
        ]
        assert dict(issues) == {
            "ID2/empty.wav": state.ISSUE_EMPTY,
            "ID3/notes.pdf": state.ISSUE_NOT_AUDIO,
            "ID5/noextension": state.ISSUE_NOT_AUDIO,
            "ID8/readme_notes.docx": state.ISSUE_NOT_AUDIO,
        }

    def test_every_audio_file_gets_a_home(self):
        """Owner's request: loose and nested files are transcribed, not skipped."""
        assert state.recording_identity("ID1/REC001.m4a") == ("ID1", "REC001.m4a")
        assert state.recording_identity("EN2.ogg") == (state.UNSORTED, "EN2.ogg")
        assert state.recording_identity("ID1/s2/REC001.m4a") == (
            "ID1",
            "s2__REC001.m4a",
        )


def test_run_project_protects_recordings_and_reports(monkeypatch, caplog, tmp_path):
    from audio_to_insight import layout, pipeline
    from audio_to_insight.config import Config, Project

    monkeypatch.setattr(nextcloud, "_READ_ONLY", set())
    monkeypatch.setattr(
        nextcloud, "list_dirs", lambda root, depth=2: set(layout.all_dirs())
    )
    monkeypatch.setattr(nextcloud, "dir_readable", lambda path: True)
    monkeypatch.setattr(
        nextcloud,
        "list_recordings",
        lambda p: [
            {"Path": "ID1/REC001.m4a", "Name": "REC001.m4a", "Size": 5},
            {"Path": "loose.m4a", "Name": "loose.m4a", "Size": 5},
        ],
    )
    seen = []

    def process_one(c, p, r, dry_run=False):
        seen.append(r)
        return pipeline.WOULD_PROCESS

    monkeypatch.setattr(pipeline, "process_one", process_one)
    config = Config.__new__(Config)
    config.audio_formats = ["m4a"]
    project = Project(remote="nc", name="Pilot")

    caplog.set_level("INFO")
    pipeline.run_project(config, project, dry_run=True)

    assert nextcloud._is_protected("nc:Pilot/Recordings/ID1/REC001.m4a")
    assert "not done: Recordings/ID1/REC001.m4a" in caplog.text
    # A loose recording is transcribed too, filed under _unsorted, and read
    # from where it is: never moved.
    assert "not done: Recordings/loose.m4a" in caplog.text
    loose = next(r for r in seen if r.name == "loose.m4a")
    assert loose.participant_id == state.UNSORTED
    assert loose.path == "nc:Pilot/Recordings/loose.m4a"


def test_notes_are_plain_uploads_never_rcat(monkeypatch):
    """Pilot: rcat went through Nextcloud's chunked upload and got 403."""
    seen = []

    def fake_run(cmd, **kwargs):
        local = next(a for a in cmd if a.endswith("note"))
        seen.append((cmd, Path(local).read_text(encoding="utf-8")))

        class R:
            returncode, stdout, stderr = 0, "", ""

        return R()

    monkeypatch.setattr(nextcloud.subprocess, "run", fake_run)
    nextcloud.write_text("nc:Pilot/Processing/ID1/a.m4a.lock", '{"token": "t"}')
    ((cmd, content),) = seen
    assert "rcat" not in cmd
    assert "copyto" in cmd and "--webdav-nextcloud-chunk-size=0" in cmd
    assert nextcloud._positional(cmd[3:])[-1] == "nc:Pilot/Processing/ID1/a.m4a.lock"
    assert content == '{"token": "t"}'


def test_a_note_into_recordings_is_refused(monkeypatch):
    monkeypatch.setattr(nextcloud, "_READ_ONLY", {REC})
    with pytest.raises(nextcloud.ReadOnlyViolation):
        nextcloud.write_text(f"{REC}/ID1/note.txt", "x")


def test_upload_dir_into_recordings_is_refused_despite_trailing_excludes(
    monkeypatch, tmp_path
):
    """The guard once read the last --exclude pattern as the destination."""
    monkeypatch.setattr(nextcloud, "_READ_ONLY", {REC})
    with pytest.raises(nextcloud.ReadOnlyViolation):
        nextcloud.upload_dir(
            tmp_path, f"{REC}/ID1", exclude=["*.wav", ".complete.json"]
        )


class TestRefusedUploadRetry:
    """Pilot: intermittent 403s on uploads despite full permissions."""

    def _fake(self, monkeypatch, outcomes):
        monkeypatch.setattr(nextcloud, "RETRY_PAUSE_SECONDS", 0)
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            code, err = outcomes[len(calls) - 1]

            class R:
                returncode, stdout, stderr = code, "", err

            return R()

        monkeypatch.setattr(nextcloud.subprocess, "run", fake_run)
        return calls

    def test_retried_one_at_a_time_and_succeeds(self, monkeypatch, tmp_path):
        calls = self._fake(monkeypatch, [(1, "Forbidden: 403 Forbidden"), (0, "")])
        nextcloud.upload_dir(tmp_path, "nc:P/Transcriptions/AI_Backup/ID1/r")
        assert len(calls) == 2
        assert "responses" in calls[1]

    def test_uploads_are_gentle_listings_are_not(self, monkeypatch, tmp_path):
        calls = self._fake(monkeypatch, [(0, ""), (0, "[]")])
        nextcloud.upload_dir(tmp_path, "nc:P/Transcriptions/AI_Backup/ID1/r")
        nextcloud._run(["lsjson", "nc:P/Recordings"])
        assert "--transfers" in calls[0] and "--tpslimit" in calls[0]
        assert "--tpslimit" not in calls[1]

    def test_server_reason_is_reported(self, monkeypatch, tmp_path):
        dump = (
            "<s:exception>Sabre\\DAV\\Exception\\NotFound</s:exception>"
            "<s:message>could not be located</s:message>"
            "<s:exception>Sabre\\DAV\\Exception\\Forbidden</s:exception>"
            "<s:message>Blocked by a rule</s:message>"
        )
        self._fake(monkeypatch, [(1, "403 Forbidden"), (1, dump)])
        with pytest.raises(nextcloud.NextcloudError, match="Blocked by a rule"):
            nextcloud.upload_dir(tmp_path, "nc:P/Transcriptions/AI_Backup/ID1/r")

    def test_downloads_are_never_retried_with_a_dump(self, monkeypatch, tmp_path):
        calls = self._fake(monkeypatch, [(1, "403 Forbidden")] * 3)
        with pytest.raises(nextcloud.NextcloudError):
            nextcloud._run(["copyto", f"{REC}/ID1/a.m4a", str(tmp_path / "a.m4a")])
        assert all("--dump" not in c for c in calls)


class TestTransientReadRetry:
    """Pilot: a 503 on one lock note made the run skip that recording."""

    def _fake(self, monkeypatch, outcomes):
        calls = []
        monkeypatch.setattr(nextcloud.time, "sleep", lambda s: None)

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            code, out, err = outcomes[len(calls) - 1]

            class R:
                returncode, stdout, stderr = code, out, err

            return R()

        monkeypatch.setattr(nextcloud.subprocess, "run", fake_run)
        return calls

    def test_503_then_success(self, monkeypatch):
        calls = self._fake(
            monkeypatch,
            [
                (1, "", "Sabre\\DAV\\Exception\\ServiceUnavailable: 503"),
                (0, "note", ""),
            ],
        )
        assert nextcloud.read_text("nc:P/Processing/ID1/a.lock") == "note"
        assert len(calls) == 2

    def test_gives_up_after_three_tries(self, monkeypatch):
        calls = self._fake(monkeypatch, [(1, "", "503 Service Unavailable")] * 3)
        with pytest.raises(nextcloud.NextcloudError):
            nextcloud.read_text("nc:P/Processing/ID1/a.lock")
        assert len(calls) == 3

    def test_real_errors_are_not_retried(self, monkeypatch):
        calls = self._fake(monkeypatch, [(1, "", "401 Unauthorized")])
        with pytest.raises(nextcloud.NextcloudError):
            nextcloud.read_text("nc:P/Processing/ID1/a.lock")
        assert len(calls) == 1

    def test_not_found_is_still_none_at_once(self, monkeypatch):
        calls = self._fake(monkeypatch, [(3, "", "directory not found")])
        assert nextcloud.read_text("nc:P/Processing/ID1/a.lock") is None
        assert len(calls) == 1

    def test_listing_retries_too(self, monkeypatch):
        calls = self._fake(monkeypatch, [(1, "", "502 Bad Gateway"), (0, "[]", "")])
        assert nextcloud.list_files("nc:P/Transcriptions/AI_Backup/ID1/a") == {}
        assert len(calls) == 2


class TestFolderSettings:
    """Every project uses the standard layout, in which nothing written to
    is inside Recordings (folder mappings are gone, 2026-10-26)."""

    def test_no_written_folder_is_in_recordings(self):
        from audio_to_insight.config import make_project

        folders = make_project("nc", "Study").folders
        recordings = folders["recordings"].casefold()
        for role, path in folders.items():
            if role != "recordings":
                assert not path.casefold().startswith(recordings), role

    def test_guard_ignores_case(self, monkeypatch):
        monkeypatch.setattr(nextcloud, "_READ_ONLY", set())
        nextcloud.protect_read_only("nc:Study/Recordings")
        with pytest.raises(nextcloud.ReadOnlyViolation):
            nextcloud._check_write(["copyto", "/tmp/x", "nc:Study/recordings/ID1/x"])

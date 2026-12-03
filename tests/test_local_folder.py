"""Projects in a folder on this Mac, no Nextcloud (owner's decision,
2026-10-15): rclone points at the folder (an `alias` remote), and everything
else is the same pipeline. These tests run the real rclone against a real
folder, with only the speech engines faked, so the read-only Recordings rule,
the reviewer protection and the completion markers are checked as they work
on a colleague's Mac.

Skipped when rclone is not installed. On the Mac the pinned one is in
~/audio-to-insight/bin; set AUDIO_TO_INSIGHT_TEST_RCLONE to use another.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from audio_to_insight import language_id, layout, nextcloud, pipeline, transcribe
from audio_to_insight.config import Config

RCLONE = os.environ.get("AUDIO_TO_INSIGHT_TEST_RCLONE") or shutil.which("rclone")
pytestmark = pytest.mark.skipif(not RCLONE, reason="rclone is not installed")

PROJECT = "Pilot Study"
SEGMENTS = [
    {"start": 0.0, "end": 2.0, "text": "Hallo", "speaker": "SPEAKER_00"},
    {"start": 2.0, "end": 4.0, "text": "Guten Tag", "speaker": "SPEAKER_01"},
]


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def tree(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): sha1(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """A colleague's Mac: projects in ~/Interviews, rclone pointed at it."""
    projects = tmp_path / "Interviews"
    study = projects / PROJECT
    (study / "Recordings" / "ID1").mkdir(parents=True)
    (study / layout.MARKER_NAME).write_text(layout.MARKER_TEXT, encoding="utf-8")
    (study / "Recordings" / "ID1" / "REC001.m4a").write_bytes(b"interview audio")

    conf = tmp_path / "rclone.conf"
    conf.write_text(f"[nc]\ntype = alias\nremote = {projects}\n", encoding="utf-8")
    monkeypatch.setattr(nextcloud, "RCLONE", RCLONE)
    monkeypatch.setattr(nextcloud, "COMMON_FLAGS", ["--config", str(conf)])
    monkeypatch.setattr(nextcloud, "_READ_ONLY", set())
    monkeypatch.setattr(nextcloud, "LOCK_SETTLE_SECONDS", 0)
    monkeypatch.delenv("NEXTCLOUD_APP_PASSWORD", raising=False)
    monkeypatch.delenv("AUDIO_TO_INSIGHT_ENGINE", raising=False)

    home = tmp_path / "home"
    (home / "state").mkdir(parents=True)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(home))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("nextcloud: {remote: nc}\n", encoding="utf-8")
    monkeypatch.setenv("AUDIO_TO_INSIGHT_CONFIG", str(config_file))

    # Language ID's own environment is not installed: UNCERTAIN -> Whisper.
    monkeypatch.setattr(language_id, "lid_python", lambda: tmp_path / "none")

    def fake_transcribe(audio, out, **kwargs):
        json_path = out / f"{audio.stem}.json"
        json_path.write_text(
            json.dumps({"language": "de", "segments": SEGMENTS}), encoding="utf-8"
        )
        (out / f"{audio.stem}.txt").write_text("Hallo\nGuten Tag\n", encoding="utf-8")
        return transcribe.TranscriptionResult(
            json_path=json_path,
            output_dir=out,
            language="de",
            diarized=True,
            aligned=True,
            n_segments=2,
            n_speakers=2,
            audio_seconds=4.0,
            wall_seconds=1.0,
            engine="whispermlx",
            engine_device="mps",
        )

    monkeypatch.setattr(transcribe, "run", fake_transcribe)
    return study


def run_once() -> None:
    assert pipeline.run_once(Config.load()) == 0


def test_a_run_on_a_local_folder(mac):
    recordings = tree(mac / "Recordings")
    run_once()

    backup = mac / "Transcriptions" / "AI_Backup" / "ID1" / "REC001"
    working = mac / "Transcriptions" / "Working_On" / "ID1" / "REC001"
    assert (backup / ".complete.w.json").is_file()
    assert (backup / "REC001_transcript.w.docx").is_file()
    assert (backup / "REC001.w.json").is_file()
    assert not list(backup.glob("*.m4a"))  # AI_Backup: machine output only
    assert (working / "REC001_transcript.docx").is_file()
    assert (working / "REC001.m4a").read_bytes() == b"interview audio"
    # The layout was created, with its READMEs, and the run report written.
    assert (mac / "Transcriptions" / "Translated" / "README.txt").is_file()
    assert "REC001.m4a" in (mac / "Processing" / "RUN_REPORT.txt").read_text()
    # No lock note is left behind; Recordings is exactly as it was.
    assert not list((mac / "Processing").rglob("*.lock"))
    assert tree(mac / "Recordings") == recordings


def test_a_second_run_changes_nothing(mac):
    run_once()
    before = tree(mac)
    run_once()
    after = tree(mac)
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    # Only the report: "transcribed in the last run" becomes "done earlier".
    assert changed == {"Processing/RUN_REPORT.txt"}
    assert "1 done earlier" in (mac / "Processing" / "RUN_REPORT.txt").read_text()
    run_once()
    assert tree(mac) == after


def test_a_reviewers_edit_is_never_overwritten(mac):
    run_once()
    working = mac / "Transcriptions" / "Working_On" / "ID1" / "REC001"
    edited = working / "REC001_transcript.docx"
    edited.write_bytes(edited.read_bytes() + b"reviewer")
    # The machine output is gone (someone deleted it): transcribed again.
    shutil.rmtree(mac / "Transcriptions" / "AI_Backup" / "ID1" / "REC001")
    run_once()
    assert edited.read_bytes().endswith(b"reviewer")
    assert (
        mac / "Transcriptions" / "AI_Backup" / "ID1" / "REC001" / ".complete.w.json"
    ).is_file()


def test_an_untouched_transcript_is_replaced(mac):
    run_once()
    backup = mac / "Transcriptions" / "AI_Backup" / "ID1" / "REC001"
    (backup / ".complete.w.json").unlink()
    run_once()  # replaced, since it is byte-identical to the AI_Backup copy
    assert (backup / ".complete.w.json").is_file()


def test_recordings_cannot_be_written(mac):
    run_once()
    target = f"nc:{PROJECT}/Recordings/ID1/REC001.m4a"
    with pytest.raises(nextcloud.ReadOnlyViolation):
        nextcloud.delete_file(target)
    with pytest.raises(nextcloud.ReadOnlyViolation):
        nextcloud.write_text(target, "x")
    assert (mac / "Recordings" / "ID1" / "REC001.m4a").read_bytes() == (
        b"interview audio"
    )


def test_local_folder_is_recognized(mac, tmp_path):
    conf = nextcloud.COMMON_FLAGS[1]
    assert nextcloud.local_folder("nc", conf) == str(tmp_path / "Interviews")
    Path(conf).write_text("[nc]\ntype = webdav\nurl = https://x\n", encoding="utf-8")
    assert nextcloud.local_folder("nc", conf) is None


def test_new_project_in_the_local_folder(mac, caplog):
    from audio_to_insight import newproject

    caplog.set_level("INFO")
    root = mac.parent / "Second Study"
    assert newproject.create(Config.load(), "Second Study") == 0
    assert (root / layout.MARKER_NAME).is_file()
    assert (root / "Transcriptions" / "Working_On" / "README.txt").is_file()
    assert list((root / "Recordings").iterdir()) == []  # nothing written there
    assert f"{root}/Recordings/" in caplog.text
    assert "Share the folder" not in caplog.text
    # The team copies a recording in; the next run transcribes it.
    (root / "Recordings" / "ID7").mkdir()
    (root / "Recordings" / "ID7" / "REC009.m4a").write_bytes(b"more audio")
    run_once()
    backup = root / "Transcriptions" / "AI_Backup" / "ID7" / "REC009"
    assert (backup / ".complete.w.json").is_file()
    # A second time: already a project, nothing changes.
    assert newproject.create(Config.load(), "Second Study") == 0  # a project

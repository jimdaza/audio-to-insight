"""Mac notifications when work finishes (notify.py; owner, 2026-10-30).

Pins: counts and project names only, never a file name or interview text;
nothing when nothing happened; the text passed as arguments, never inside
the AppleScript; off with AUDIO_TO_INSIGHT_NOTIFY=0 and off the Mac; never
an error."""

from __future__ import annotations

import subprocess

import pytest
from test_local_folder import RCLONE, run_once

from audio_to_insight import notify

# Its fixture `mac`: a projects folder on the Mac, rclone pointed at it.
pytest_plugins = ["test_local_folder"]


@pytest.fixture
def osascript(monkeypatch):
    sent = []
    monkeypatch.setattr(notify.sys, "platform", "darwin")
    monkeypatch.setattr(notify.shutil, "which", lambda name: "/usr/bin/osascript")
    monkeypatch.delenv("AUDIO_TO_INSIGHT_NOTIFY", raising=False)

    def run(cmd, **kw):
        sent.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(notify.subprocess, "run", run)
    return sent


def test_the_text_is_an_argument_never_the_script(osascript):
    assert notify.send('Study "A"; do shell script "rm"', subtitle="x")
    (cmd,) = osascript
    script = " ".join(cmd[1 : 1 + len(notify._SCRIPT)])
    assert "rm" not in script and "Study" not in script
    assert cmd[-3:] == [notify.TITLE, 'Study "A"; do shell script "rm"', "x"]


def test_off_by_setting_and_off_the_mac(osascript, monkeypatch):
    monkeypatch.setenv("AUDIO_TO_INSIGHT_NOTIFY", "0")
    assert not notify.send("x")
    monkeypatch.delenv("AUDIO_TO_INSIGHT_NOTIFY")
    monkeypatch.setattr(notify.sys, "platform", "linux")
    assert not notify.send("x")
    assert not osascript


def test_a_failure_to_show_it_is_never_an_error(osascript, monkeypatch):
    def broken(cmd, **kw):
        raise OSError("no GUI session")

    monkeypatch.setattr(notify.subprocess, "run", broken)
    assert notify.send("x") is False


def test_a_run_with_news(osascript):
    message, subtitle = notify.run_message(
        {
            "Study A": {"transcribed": 2, "translated": 1, "attention": 0},
            "Study B": {"transcribed": 0, "translated": 0, "attention": 1},
        }
    )
    assert message == (
        "Study A: 2 transcribed, 1 translated. 1 needs attention: see "
        "RUN_REPORT.txt in Processing"
    )
    assert subtitle == "Run finished: Study A"


def test_a_quiet_run_sends_nothing():
    assert notify.run_message({"Study A": {"transcribed": 0, "translated": 0}}) is None
    assert notify.run_message({}) is None


@pytest.mark.skipif(not RCLONE, reason="rclone is not installed")
def test_the_run_notifies_with_counts_only(mac, monkeypatch):
    """Through the real end of a run (a projects folder, the real rclone):
    one notification, counts and the project's name only."""
    sent = []
    monkeypatch.setattr(
        notify, "send", lambda m, subtitle="", title="": sent.append((m, subtitle))
    )
    run_once()
    assert sent == [(f"{mac.name}: 1 transcribed", f"Run finished: {mac.name}")]
    assert all("REC001" not in m for m, _ in sent)
    sent.clear()
    run_once()  # nothing new: quiet
    assert sent == []


def test_translation_and_coding_say_when_they_are_done():
    from pathlib import Path

    src = Path(notify.__file__).resolve().parents[1]
    assert (
        "_notify_done(done, skipped, failed)"
        in (src / "audio_to_insight/translate.py").read_text()
    )
    assert "Coding evaluation finished" in (src / "analysis/coding_eval.py").read_text()
    native = (src.parent / "scripts/native.sh").read_text()
    assert "audio_to_insight.notify" in native.split("translate-compare)", 1)[1]

"""Make `src/` importable, so `make test` works without installing the package."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture(autouse=True)
def _own_home_folder(tmp_path_factory, monkeypatch):
    """No test reads or writes the real ~/audio-to-insight (models, the
    language ID environment, bench rows): each gets an empty one."""
    monkeypatch.setenv(
        "AUDIO_TO_INSIGHT_HOME", str(tmp_path_factory.mktemp("audio-to-insight"))
    )
    # Language ID one process per recording, whatever this machine's memory;
    # tests/test_lid_worker.py turns the kept worker on itself.
    monkeypatch.setenv("AUDIO_TO_INSIGHT_LID_KEEP_LOADED", "0")
    # The backend chosen at make setup on this machine never decides a test.
    monkeypatch.delenv("AUDIO_TO_INSIGHT_BACKEND", raising=False)


@pytest.fixture(autouse=True)
def _no_real_notifications(monkeypatch):
    """No test flashes a real Mac notification: the designed off switch is
    set for every test (tests/test_notify.py opts back in explicitly and
    stubs osascript)."""
    monkeypatch.setenv("AUDIO_TO_INSIGHT_NOTIFY", "0")


@pytest.fixture(autouse=True)
def _no_browser(monkeypatch):
    """No test opens a browser window: scripts/nextcloud_login.sh skips its
    `open` when this is 1 (it still prints the login address)."""
    monkeypatch.setenv("AUDIO_TO_INSIGHT_NO_BROWSER", "1")


@pytest.fixture(autouse=True)
def _an_apple_silicon_mac(monkeypatch):
    """Tests describe an Apple Silicon Mac, whatever machine runs them (the
    GPU engines' defaults); tests/test_platforms.py covers the CPU machines
    (the Linux VM)."""
    from audio_to_insight import platforms

    monkeypatch.setattr(platforms, "apple_gpu", lambda: True)

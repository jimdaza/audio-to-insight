"""Runs on a schedule (owner's decision, 2026-10-26): `make schedule`
installs a launchd agent that starts one run every hour by default and lets
it exit; nothing keeps running in between. launchd itself is macOS only, so
these tests check what the script writes and decides.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "schedule.sh"


def _sh(*args, env=None, home=None):
    base = {"PATH": os.environ["PATH"], "HOME": str(home or REPO)}
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env={**base, **(env or {})},
        check=False,
    )


def test_the_agent_runs_one_run_every_hour(tmp_path):
    out = _sh("plist", "60", env={"AUDIO_TO_INSIGHT_HOME": str(tmp_path / "a&b")})
    agent = plistlib.loads(out.stdout.encode())
    assert agent["StartInterval"] == 3600
    assert agent["RunAtLoad"] is False  # not at login: on the hour
    assert agent["ProgramArguments"] == ["/bin/bash", str(SCRIPT), "run"]
    assert agent["EnvironmentVariables"]["A2I_ALLOW_BATTERY"] == "0"
    # An odd character in a path still gives a valid file.
    assert agent["EnvironmentVariables"]["AUDIO_TO_INSIGHT_HOME"].endswith("a&b")
    assert agent["StandardOutPath"].endswith("logs/schedule.log")
    # Nothing that keeps the job alive between runs.
    assert "KeepAlive" not in agent


@pytest.mark.parametrize("minutes", ["5", "0", "abc", "2000"])
def test_unreasonable_intervals_are_refused(minutes):
    result = _sh("install", minutes)
    assert result.returncode == 1 and "EVERY must be" in result.stdout


def _fake_pmset(tmp_path, power):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pmset = bin_dir / "pmset"
    pmset.write_text(f"#!/bin/sh\necho \"Now drawing from '{power}'\"\n")
    pmset.chmod(0o755)
    return f"{bin_dir}:{os.environ['PATH']}"


def test_a_scheduled_run_waits_while_on_battery(tmp_path):
    env = {
        "PATH": _fake_pmset(tmp_path, "Battery Power"),
        "AUDIO_TO_INSIGHT_HOME": str(tmp_path / "home"),
    }
    result = _sh("run", env=env)
    assert result.returncode == 0 and "On battery: skipped" in result.stdout


def test_the_schedule_log_stays_small(tmp_path):
    logs = tmp_path / "home" / "logs"
    logs.mkdir(parents=True)
    (logs / "schedule.log").write_bytes(b"x" * 5_000_001)
    env = {
        "PATH": _fake_pmset(tmp_path, "Battery Power"),
        "AUDIO_TO_INSIGHT_HOME": str(tmp_path / "home"),
    }
    _sh("run", env=env)
    assert (logs / "schedule.log.1").stat().st_size == 5_000_001
    assert not (logs / "schedule.log").exists()  # launchd starts a new one


def test_status_without_a_schedule(tmp_path):
    result = _sh("status", home=tmp_path)
    assert result.returncode == 0 and "No scheduled runs" in result.stdout

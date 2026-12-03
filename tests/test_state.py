"""Tests for completion sentinels and machine partitioning.

The first test here is the regression test for the bug in the original
transcribe.sh: a partially written output folder must not count as complete.
"""

from __future__ import annotations

from audio_to_insight.state import (
    is_complete,
    mark_complete,
    read_sentinel,
)


class TestCompletionSentinel:
    def test_partial_output_is_not_complete(self, tmp_path):
        # Exactly the old failure mode: files present, run died mid-copy.
        out = tmp_path / "ID1" / "REC001"
        out.mkdir(parents=True)
        (out / "REC001.json").write_text("{}")
        (out / "REC001.txt").write_text("partial")

        assert is_complete(out) is False, (
            "a non-empty folder must never be read as finished"
        )

    def test_empty_folder_is_not_complete(self, tmp_path):
        out = tmp_path / "empty"
        out.mkdir()
        assert is_complete(out) is False

    def test_transcribed_but_not_uploaded_is_not_complete(self, tmp_path):
        out = tmp_path / "pending"
        mark_complete(
            out,
            source_file="a.wav",
            outputs=["a.json"],
            model="large-v3",
            compute_type="int8",
            language="de",
            duration_seconds=100.0,
            wall_seconds=200.0,
            uploaded=False,
        )
        assert is_complete(out) is False, (
            "work is only complete once the upload has succeeded"
        )

    def test_uploaded_is_complete(self, tmp_path):
        out = tmp_path / "done"
        mark_complete(
            out,
            source_file="a.wav",
            outputs=["a.json", "a_transcript.docx"],
            model="large-v3",
            compute_type="int8",
            language="de",
            duration_seconds=100.0,
            wall_seconds=200.0,
            uploaded=True,
        )
        assert is_complete(out) is True

    def test_sentinel_records_provenance(self, tmp_path):
        out = tmp_path / "prov"
        mark_complete(
            out,
            source_file="interview.m4a",
            outputs=["interview.json"],
            model="large-v3",
            compute_type="float32",
            language="es",
            duration_seconds=3600.0,
            wall_seconds=5400.0,
            git_sha="abc1234",
            diarized=True,
            deidentified=True,
            uploaded=True,
        )
        data = read_sentinel(out)
        assert data["model"] == "large-v3"
        assert data["compute_type"] == "float32"
        assert data["language"] == "es"
        assert data["git_sha"] == "abc1234"
        assert data["deidentified"] is True
        assert data["host"]

    def test_corrupt_sentinel_is_not_complete(self, tmp_path):
        out = tmp_path / "corrupt"
        out.mkdir()
        (out / ".complete.json").write_text("{not json")
        assert is_complete(out) is False


class TestShortError:
    def test_keeps_only_the_gist(self):
        from audio_to_insight import state

        err = (
            "whisperx failed on a.wav after all fallbacks. whisperx was killed (exit -9): "
            "almost certainly out of memory.\nmkdir -p failed for path /home/appuser/.config\n"
            "Traceback (most recent call last):\n  File x"
        )
        short = state.short_error(err)
        assert "out of memory" in short
        assert "Traceback" not in short and len(short) <= 300

    def test_failure_note_uses_it(self):
        import json
        from datetime import datetime, timezone

        from audio_to_insight import state

        note = json.loads(
            state.failure_note(
                None,
                "mac",
                "line one\nline two\nline three",
                datetime.now(timezone.utc),
            )
        )
        assert note["last_error"] == "line one | line two"


def test_a_mac_keeps_its_name_on_every_network(monkeypatch):
    """Found on the Mac (2026-11-02): on DKFZ's VPN socket.gethostname() is
    a name of the VPN's own, elsewhere something else, so one
    Mac became a new machine with every network. The Mac's own name
    (LocalHostName) is used; the override still wins; elsewhere the
    hostname as before."""
    import subprocess
    import sys

    from audio_to_insight import bench, state

    monkeypatch.delenv("HOSTNAME_OVERRIDE", raising=False)
    monkeypatch.setattr(state.socket, "gethostname", lambda: "vpn-host.example")
    asked = []

    def scutil(cmd, **kwargs):
        asked.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Jimmys-MacBook-Pro\n")

    monkeypatch.setattr(state.subprocess, "run", scutil)
    monkeypatch.setattr(sys, "platform", "darwin")
    state._machine_name.cache_clear()
    try:
        assert state.hostname() == "Jimmys-MacBook-Pro"
        assert asked == [["/usr/sbin/scutil", "--get", "LocalHostName"]]
        assert bench._host_facts()["host"] == "Jimmys-MacBook-Pro"
        monkeypatch.setenv("HOSTNAME_OVERRIDE", "the-vm")
        assert state.hostname() == "the-vm"
        monkeypatch.delenv("HOSTNAME_OVERRIDE")
        monkeypatch.setattr(sys, "platform", "linux")
        state._machine_name.cache_clear()
        assert state.hostname() == "vpn-host.example"
    finally:
        state._machine_name.cache_clear()

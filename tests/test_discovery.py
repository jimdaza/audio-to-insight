"""Projects are found by their audio-to-insight.project marker.

A new project needs no config change: unzip the template, upload, done. A
folder without the marker is never touched, even if it looks like a project.
"""

from __future__ import annotations

import pytest

from audio_to_insight import layout, nextcloud, pipeline
from audio_to_insight.config import (
    Config,
    ConfigError,
    NextcloudConfig,
    Project,
    make_project,
    parse_marker,
)


class TestParseMarker:
    def test_shipped_template_marker_means_standard_layout(self):
        assert parse_marker(layout.MARKER_TEXT, "m") == {}

    def test_empty_file_means_standard_layout(self):
        assert parse_marker("", "m") == {}

    def test_a_folder_mapping_is_refused(self):
        """Older layouts are gone (owner, 2026-10-26): a marker that still
        maps folders is refused with what to do, never half-read."""
        with pytest.raises(ConfigError, match="no longer read"):
            parse_marker('folders:\n  translated: "Final"\n', "m")
        p = make_project("nc", "Shared/Study")
        assert p.path("recordings") == "nc:Shared/Study/Recordings"

    def test_transcription_only(self):
        """Owner, 2026-11-28: one line in a project's marker switches off
        translation and AI coding there; both are on unless it is there."""
        assert parse_marker("translate_and_code: false\n", "m") == {
            "translate_and_code": False
        }
        assert parse_marker("translate_and_code: true\n", "m") == {
            "translate_and_code": True
        }
        # The shipped marker mentions the line, commented out: everything on.
        assert "# translate_and_code: false" in layout.MARKER_TEXT
        assert "translate_and_code" not in parse_marker(layout.MARKER_TEXT, "m")

    @pytest.mark.parametrize("value", ['"false"', "no-thanks", "0", "flase"])
    def test_the_switch_takes_only_true_or_false(self, value):
        """A typo must never quietly leave translation on, or off. (YAML
        reads a bare no as false, which is meant.)"""
        with pytest.raises(ConfigError, match="true or false"):
            parse_marker(f"translate_and_code: {value}\n", "m")

    def test_unknown_key_is_rejected(self):
        with pytest.raises(ConfigError, match="unknown key"):
            parse_marker("project: x\n", "m")

    def test_invalid_yaml_is_rejected(self):
        with pytest.raises(ConfigError, match="not valid YAML"):
            parse_marker("folders: [unclosed\n", "m")


def _config(listed=(), discover=True):
    config = Config.__new__(Config)
    config.nextcloud = NextcloudConfig(
        remote="nc",
        projects=[Project(remote="nc", name=n) for n in listed],
        discover=discover,
    )
    return config


@pytest.fixture
def account(monkeypatch):
    markers: dict[str, str | None] = {}

    def find_markers(remote, name, depth):
        assert name == layout.MARKER_NAME
        return sorted(markers)

    def read_text(path):
        folder = path.split(":", 1)[1].rsplit("/", 1)[0]
        return markers.get(folder)

    monkeypatch.setattr(nextcloud, "find_markers", find_markers)
    monkeypatch.setattr(nextcloud, "read_text", read_text)
    return markers


class TestDiscoverProjects:
    def test_marked_folders_become_projects(self, account):
        account["Pilot Test"] = layout.MARKER_TEXT
        account["Group/Other Study"] = ""
        names = [p.name for p in pipeline.discover_projects(_config())]
        assert names == ["Group/Other Study", "Pilot Test"]

    def test_a_marker_with_a_folder_mapping_is_skipped_and_said(self, account, caplog):
        account["Shared/Older Study"] = 'folders:\n  translated: "Final"\n'
        account["Pilot Test"] = ""
        names = [p.name for p in pipeline.discover_projects(_config())]
        assert names == ["Pilot Test"]
        assert "no longer read" in caplog.text

    def test_config_entry_is_the_standard_layout(self, account):
        account["Pilot Test"] = ""
        (p,) = pipeline.discover_projects(_config(listed=["Pilot Test"]))
        assert p.folders == layout.FOLDERS

    def test_nested_marker_is_ignored(self, account):
        account["Pilot Test"] = ""
        account["Pilot Test/Recordings/ID1"] = ""
        names = [p.name for p in pipeline.discover_projects(_config())]
        assert names == ["Pilot Test"]

    def test_broken_marker_skips_only_that_project(self, account, caplog):
        account["Good"] = ""
        account["Bad"] = "folders: {inbox: In}\n"
        names = [p.name for p in pipeline.discover_projects(_config())]
        assert names == ["Good"]
        assert "Skipping project 'Bad'" in caplog.text

    def test_discovery_off_uses_config_only(self, account):
        account["Pilot Test"] = ""
        names = [p.name for p in pipeline.discover_projects(_config(["Listed"], False))]
        assert names == ["Listed"]

    def test_no_marker_no_project(self, account):
        assert pipeline.discover_projects(_config()) == []


def test_find_markers_parses_rclone_output(monkeypatch):
    import json

    class R:
        returncode, stderr = 0, ""
        stdout = json.dumps(
            [
                {
                    "Path": "Pilot Test/audio-to-insight.project",
                    "Name": "audio-to-insight.project",
                },
                {
                    "Path": "audio-to-insight.project",
                    "Name": "audio-to-insight.project",
                },
                {
                    "Path": "A/B/audio-to-insight.project",
                    "Name": "audio-to-insight.project",
                },
            ]
        )

    seen = []
    monkeypatch.setattr(
        nextcloud.subprocess, "run", lambda cmd, **k: seen.append(cmd) or R()
    )
    found = nextcloud.find_markers("nc", layout.MARKER_NAME, 4)
    # A marker at the account root is not a project folder.
    assert found == ["A/B", "Pilot Test"]
    assert "--include" in seen[0] and "--max-depth" in seen[0]


def test_find_markers_skips_an_unreadable_folder(monkeypatch, caplog):
    """Pilot: a deleted Processing/ still listed by Nextcloud stopped the run."""

    class R:
        returncode = 3
        stdout = (
            '[\n{"Path":"Pilot Test/audio-to-insight.project",'
            '"Name":"audio-to-insight.project","IsDir":false}\n]\n'
        )
        stderr = (
            "2026/10/08 17:21:41 ERROR : Pilot Test/Processing: error listing: "
            "directory not found\n"
        )

    monkeypatch.setattr(nextcloud.subprocess, "run", lambda cmd, **k: R())
    found = nextcloud.find_markers("nc", layout.MARKER_NAME, 4)
    assert found == ["Pilot Test"]
    assert "Pilot Test/Processing" in caplog.text


def test_find_markers_other_failures_still_raise(monkeypatch):
    import pytest

    class R:
        returncode = 1
        stdout = ""
        stderr = "ERROR : couldn't connect"

    monkeypatch.setattr(nextcloud.subprocess, "run", lambda cmd, **k: R())
    with pytest.raises(nextcloud.NextcloudError):
        nextcloud.find_markers("nc", layout.MARKER_NAME, 4)

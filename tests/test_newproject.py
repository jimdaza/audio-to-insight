"""make new-project: a ready-to-use project, never over an existing folder."""

import pytest

from audio_to_insight import layout, newproject, nextcloud


class _Config:
    class nextcloud:
        remote = "nc"


@pytest.fixture
def world(monkeypatch):
    w = {"exists": None, "made": [], "notes": {}, "fail_on": None}
    monkeypatch.setattr(nextcloud, "use_password_from_env", lambda r: None)
    monkeypatch.setattr(nextcloud, "check_connection", lambda r: None)
    monkeypatch.setattr(nextcloud, "list_files", lambda p: w["exists"])
    monkeypatch.setattr(nextcloud, "make_dir", w["made"].append)

    def write_text(path, text):
        if w["fail_on"] and path.endswith(w["fail_on"]):
            raise nextcloud.NextcloudError("503")
        w["notes"][path] = text

    monkeypatch.setattr(nextcloud, "write_text", write_text)
    return w


def test_creates_layout_readmes_and_marker_last(world):
    assert newproject.create(_Config, "My Study") == 0
    assert world["made"] == [f"nc:My Study/{d}" for d in layout.all_dirs()]
    paths = list(world["notes"])
    assert paths[-1] == f"nc:My Study/{layout.MARKER_NAME}"
    assert world["notes"]["nc:My Study/README.txt"] == layout.root_readme()
    assert "nc:My Study/Transcriptions/Working_On/README.txt" in paths
    # Nothing is ever written inside Recordings.
    assert not any("/Recordings/" in p for p in paths)


def test_existing_folder_without_marker_is_never_touched(world):
    world["exists"] = {"Recordings": {"IsDir": True}}
    assert newproject.create(_Config, "Old Study") == 1
    assert world["made"] == [] and world["notes"] == {}


def test_existing_project_is_left_alone(world):
    world["exists"] = {layout.MARKER_NAME: {"IsDir": False}}
    assert newproject.create(_Config, "P") == 0
    assert world["made"] == [] and world["notes"] == {}


def test_failure_part_way_leaves_no_marker(world):
    world["fail_on"] = "Working_On/README.txt"
    assert newproject.create(_Config, "P") == 1
    assert f"nc:P/{layout.MARKER_NAME}" not in world["notes"]


@pytest.mark.parametrize("bad", ["", "  ", "/", "a/../b", "../x", "a//b", "./x"])
def test_unusable_names_are_refused(world, bad):
    assert newproject.create(_Config, bad) == 2
    assert world["made"] == []


def test_subfolders_and_spaces_are_cleaned():
    assert newproject.clean_name(" Group / My Study/ ") == "Group/My Study"

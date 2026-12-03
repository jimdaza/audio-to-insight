"""Everything in one folder (owner's decision, 2026-10-26):

    ~/audio-to-insight/  app/ (the program)  system/ (what the pipeline
                         installs)  workspace/ (projects on this Mac)

These tests run the real scripts against a fake home folder: the one-time
move of an older install into system/, the installer placing itself in
app/, and make move-workspace.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _env(home: Path, **extra) -> dict[str, str]:
    env = {"PATH": os.environ["PATH"], "HOME": str(home)}
    env.update(extra)
    return env


def _program(where: Path) -> Path:
    """A copy of the scripts the tests run, standing in for the program."""
    (where / "scripts").mkdir(parents=True)
    for name in (
        "paths.sh",
        "privacy_env.sh",
        "ask.sh",
        "tidy_layout.sh",
        "move_workspace.sh",
    ):
        shutil.copy(REPO / "scripts" / name, where / "scripts" / name)
    shutil.copy(REPO / "install.sh", where / "install.sh")
    return where


# -- the one-time move of an older install -------------------------------------


def _old_install(home: Path) -> Path:
    top = home / "audio-to-insight"
    for d in ("models/huggingface/hub", "state", "logs", "staging/P/ID1/R", "bin"):
        (top / d).mkdir(parents=True)
    (top / "models/huggingface/hub/weights.bin").write_bytes(b"w")
    (top / "state/bench.jsonl").write_text("{}\n")
    (top / "staging/P/ID1/R/.complete.json").write_text("{}")
    for env in ("venv", "venv-lid"):
        (top / env).mkdir()
        (top / env / "pyvenv.cfg").write_text("home = /old\n")
    (top / "python/cpython-3.11").mkdir(parents=True)
    (top / "notes.txt").write_text("mine")
    return top


def test_an_older_install_moves_into_system(tmp_path):
    home = tmp_path / "home"
    top = _old_install(home)
    program = _program(tmp_path / "Downloads" / "audio-to-insight-Mac")
    result = subprocess.run(
        ["bash", str(program / "scripts/tidy_layout.sh")],
        env=_env(home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout
    system = top / "system"
    # Data moved, byte for byte; nothing downloaded again.
    assert (system / "models/huggingface/hub/weights.bin").read_bytes() == b"w"
    assert (system / "state/bench.jsonl").read_text() == "{}\n"
    assert (system / "staging/P/ID1/R/.complete.json").exists()
    assert (system / "bin").is_dir()
    # Environments remember their folder: removed, to be built again.
    for gone in ("venv", "venv-lid", "python", "models", "state"):
        assert not (top / gone).exists(), gone
    # Anything else is only named, never touched.
    assert (top / "notes.txt").read_text() == "mine"
    assert "notes.txt" in result.stdout
    # A second time there is nothing to do.
    again = subprocess.run(
        ["bash", str(program / "scripts/tidy_layout.sh")],
        env=_env(home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert again.returncode == 0 and "Tidying" not in again.stdout


def test_a_folder_that_is_not_an_environment_is_left(tmp_path):
    home = tmp_path / "home"
    top = home / "audio-to-insight"
    (top / "venv").mkdir(parents=True)
    (top / "venv" / "my-data.csv").write_text("x")  # not a Python environment
    program = _program(tmp_path / "p")
    out = subprocess.run(
        ["bash", str(program / "scripts/tidy_layout.sh")],
        env=_env(home),
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    assert (top / "venv" / "my-data.csv").exists()
    assert "does not look like a Python environment" in out


# -- the installer puts the program in app/ -------------------------------------


def _place(program: Path, home: Path, answer: str = "\n"):
    """Run install.sh's place_program, with the restarted installer replaced
    by a stand-in that says where it started."""
    script = f'REPO_DIR="{program}"\n. "{program}/install.sh"\nplace_program\n'
    return subprocess.run(
        ["bash", "-c", script],
        input=answer,
        env=_env(home),
        capture_output=True,
        text=True,
        check=False,
    )


def _stand_in(program: Path) -> None:
    """After the move, the real installer would start again: here it says
    where it was started, from the moved copy."""
    text = (program / "install.sh").read_text()
    text = text.replace(
        '[ "${BASH_SOURCE[0]}" = "$0" ] && main "$@"',
        '[ "${BASH_SOURCE[0]}" = "$0" ] && echo "STARTED IN $PWD placed=$A2I_PLACED"',
    )
    (program / "install.sh").write_text(text)


def test_the_installer_moves_itself_into_app(tmp_path):
    home = tmp_path / "home"
    program = _program(home / "Downloads" / "audio-to-insight-Mac")
    _stand_in(program)
    result = _place(program, home)
    app = home / "audio-to-insight" / "app"
    assert result.returncode == 0, result.stdout + result.stderr
    assert (app / "install.sh").exists() and not program.exists()
    assert f"STARTED IN {app} placed=1" in result.stdout


def test_a_new_version_keeps_the_settings_and_the_old_copy(tmp_path):
    home = tmp_path / "home"
    app = _program(home / "audio-to-insight" / "app")
    (app / ".env").write_text("HF_TOKEN=hf_x\n")
    (app / "config").mkdir()
    (app / "config" / "rclone.conf").write_text("[nc]\n")
    (app / "model-pack").mkdir()
    new = _program(home / "Downloads" / "audio-to-insight-Mac")
    _stand_in(new)
    result = _place(new, home, answer="\n")  # Return: yes, replace
    assert result.returncode == 0, result.stdout + result.stderr
    assert (app / ".env").read_text() == "HF_TOKEN=hf_x\n"
    assert (app / "config" / "rclone.conf").exists()
    assert (app / "model-pack").is_dir()
    (previous,) = (home / "audio-to-insight").glob("app-previous-*")
    assert (previous / ".env").exists()  # never deleted


def test_saying_no_changes_nothing(tmp_path):
    home = tmp_path / "home"
    app = _program(home / "audio-to-insight" / "app")
    new = _program(home / "Downloads" / "audio-to-insight-Mac")
    result = _place(new, home, answer="n\n")
    assert result.returncode == 1 and new.exists() and app.exists()
    assert not list((home / "audio-to-insight").glob("app-previous-*"))


def test_already_in_place_is_left_alone(tmp_path):
    home = tmp_path / "home"
    app = _program(home / "audio-to-insight" / "app")
    result = _place(app, home)
    assert result.returncode == 0 and app.exists()


# -- make move-workspace --------------------------------------------------------


def _local_setup(home: Path, projects: Path) -> Path:
    program = _program(home / "audio-to-insight" / "app")
    (program / "config").mkdir()
    (program / "config" / "rclone.conf").write_text(
        f"[nc]\ntype = alias\nremote = {projects}\n"
    )
    (program / ".env").write_text(f"HF_TOKEN=hf_x\nPROJECTS_FOLDER={projects}\n")
    return program


def _move(program: Path, home: Path):
    return subprocess.run(
        ["bash", str(program / "scripts/move_workspace.sh")],
        env=_env(home),
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_projects_folder_moves_into_workspace(tmp_path):
    home = tmp_path / "home"
    old = home / "Interviews"
    (old / "Study" / "Recordings" / "ID1").mkdir(parents=True)
    (old / "Study" / "Recordings" / "ID1" / "a.m4a").write_bytes(b"audio")
    program = _local_setup(home, old)
    result = _move(program, home)
    assert result.returncode == 0, result.stdout
    workspace = home / "audio-to-insight" / "workspace"
    assert (workspace / "Study/Recordings/ID1/a.m4a").read_bytes() == b"audio"
    assert not old.exists()
    assert f"remote = {workspace}\n" in (program / "config/rclone.conf").read_text()
    assert f"PROJECTS_FOLDER={workspace}" in (program / ".env").read_text()
    assert "HF_TOKEN=hf_x" in (program / ".env").read_text()  # the rest kept
    assert _move(program, home).returncode == 0  # already there: nothing to do


def test_a_workspace_with_files_is_never_overwritten(tmp_path):
    home = tmp_path / "home"
    old = home / "Interviews"
    old.mkdir(parents=True)
    workspace = home / "audio-to-insight" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "other.txt").write_text("x")
    program = _local_setup(home, old)
    result = _move(program, home)
    assert result.returncode == 1 and old.exists()
    assert (workspace / "other.txt").exists()


@pytest.mark.parametrize("conf", ["[nc]\ntype = webdav\nurl = https://x\n"])
def test_nextcloud_has_nothing_to_move(tmp_path, conf):
    home = tmp_path / "home"
    program = _program(home / "audio-to-insight" / "app")
    (program / "config").mkdir()
    (program / "config" / "rclone.conf").write_text(conf)
    result = _move(program, home)
    assert result.returncode == 1 and "Nextcloud" in result.stdout

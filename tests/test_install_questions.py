"""Every yes/no question takes only its own answers (owner, 2026-10-26):
y, yes, n, no, or Return for the default; anything else is asked again
(a project name typed at "[y/N]" once counted as "no", and nothing was
created). scripts/ask.sh, used by install.sh and setup.sh."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _ask(answers: str, tmp_path: Path) -> str:
    """Run first_project_ask with `make` replaced by a stand-in that says
    what it was asked to create."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    make = bin_dir / "make"
    make.write_text('#!/bin/sh\nfor a in "$@"; do echo "MAKE: $a"; done\n')
    make.chmod(0o755)
    script = f'REPO_DIR="{REPO}"\n. "{REPO}/install.sh"\nfirst_project_ask\n'
    return subprocess.run(
        ["bash", "-c", script],
        input=answers,
        capture_output=True,
        text=True,
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path)},
        check=True,
    ).stdout


@pytest.mark.parametrize(
    ("answers", "created"),
    [
        ("y\nNeighborhood Health Study\n", "Neighborhood Health Study"),
        ("yes\n  Pilot  \n", "Pilot"),
        ("Study\ny\nStudy\n", "Study"),  # a name first: asked again
        ("\n", None),
        ("n\n", None),
        ("y\n\n", None),  # yes, but no name
    ],
)
def test_y_or_n_and_then_the_name(answers, created, tmp_path):
    out = _ask(answers, tmp_path)
    if created:
        assert f"MAKE: NAME={created}" in out
    else:
        assert "MAKE:" not in out and "No project created now" in out


def test_anything_else_is_asked_again(tmp_path):
    out = _ask("Study\nn\n", tmp_path)
    assert "Please type y (yes) or n (no)" in out and "MAKE:" not in out


def _yes_no(default: str, answers: str) -> subprocess.CompletedProcess:
    script = f'. "{REPO}/scripts/ask.sh"\nask_yes_no "Go?" {default} && echo YES || echo NO\n'
    return subprocess.run(
        ["bash", "-c", script],
        input=answers,
        capture_output=True,
        text=True,
        check=True,
    )


@pytest.mark.parametrize(
    ("default", "answers", "said"),
    [
        ("N", "\n", "NO"),
        ("Y", "\n", "YES"),
        ("N", "YES\n", "YES"),
        ("Y", "No\n", "NO"),
        ("Y", "", "NO"),  # no input at all: never a yes
        ("N", "maybe\nsure\ny\n", "YES"),  # asked again until y or n
    ],
)
def test_yes_or_no_and_nothing_else(default, answers, said):
    result = _yes_no(default, answers)
    assert result.stdout.strip().splitlines()[-1] == said
    if "maybe" in answers:
        assert result.stdout.count("Please type y (yes) or n (no)") == 2


def test_every_yes_no_question_uses_the_one_rule():
    for path in ("install.sh", "scripts/setup.sh"):
        text = (REPO / path).read_text()
        assert "[y/N] " not in text and "[Y/n] " not in text, path
        assert "ask_yes_no" in text, path

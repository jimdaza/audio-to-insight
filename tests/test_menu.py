"""The menu (make menu; owner, 2026-10-31: foolproof for the user), with a
stand-in make that records what it was asked to do.

Pins: every choice runs the make command the guides describe; a file
dragged from Finder (backslashes, quotes, a trailing space) reaches make
as one exact path; only a _CORRECTED file is translated; a wrong number is
asked again; end of input quits; every make target the menu names exists;
the double-click starter opens the menu."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def menu(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    called = tmp_path / "called.txt"
    fake = bin_dir / "make"
    fake.write_text(
        '#!/bin/bash\nfor a in "$@"; do printf "[%s]" "$a"; done >> '
        f'"{called}"\necho >> "{called}"\n'
    )
    fake.chmod(0o755)

    def run(answers: str) -> tuple[str, list[str]]:
        done = subprocess.run(
            ["bash", "scripts/menu.sh"],
            cwd=REPO,
            input=answers,
            capture_output=True,
            text=True,
            env={
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "HOME": str(tmp_path),
                "AUDIO_TO_INSIGHT_HOME": str(tmp_path / "system"),
            },
            timeout=30,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        lines = called.read_text().splitlines() if called.exists() else []
        return done.stdout, lines

    return run


@pytest.mark.parametrize(
    "choice, target",
    [("1", "run"), ("2", "dry-run"), ("5", "demo"), ("6", "doctor"), ("9", "update")],
)
def test_each_choice_runs_its_make_command(menu, choice, target):
    _, called = menu(f"{choice}\n\nq\n")
    assert called == [f"[--no-print-directory][{target}]"]


@pytest.mark.parametrize(
    "typed",
    [
        "{d}/My\\ Interview_transcript_CORRECTED.docx ",  # dragged: backslashes
        "'{d}/My Interview_transcript_CORRECTED.docx'",  # dragged: quotes
        '"{d}/My Interview_transcript_CORRECTED.docx"',
    ],
)
def test_a_dragged_file_reaches_make_exactly(menu, tmp_path, typed):
    folder = tmp_path / "Reviewed files"
    folder.mkdir()
    path = folder / "My Interview_transcript_CORRECTED.docx"
    path.write_bytes(b"docx")
    _, called = menu("3\n" + typed.format(d=folder) + "\n\nq\n")
    assert called == [f"[--no-print-directory][translate-file][FILE={path}]"]


def test_only_a_reviewed_file_is_translated(menu, tmp_path):
    raw = tmp_path / "REC001_transcript.docx"
    raw.write_bytes(b"docx")
    out, called = menu(f"3\n{raw}\n\nq\n")
    assert called == [] and "_CORRECTED.docx" in out


def test_a_missing_file_is_asked_again(menu, tmp_path):
    good = tmp_path / "a_CORRECTED.docx"
    good.write_bytes(b"docx")
    out, called = menu(f"3\n{tmp_path}/nothing.docx\n{good}\n\nq\n")
    assert "Not a file on this Mac" in out
    assert called == [f"[--no-print-directory][translate-file][FILE={good}]"]


def test_a_new_project_by_name(menu):
    _, called = menu("8\nStudy two\n\nq\n")
    assert called == ["[--no-print-directory][new-project][NAME=Study two]"]


def test_a_wrong_number_and_the_end_of_input(menu):
    out, called = menu("42\nhello\n")
    assert out.count("Type a number from the list") == 2 and called == []


def test_every_target_it_names_exists():
    script = (REPO / "scripts" / "menu.sh").read_text()
    makefile = (REPO / "Makefile").read_text()
    targets = set(re.findall(r"^([a-z][a-z-]*):", makefile, re.MULTILINE))
    named = set(re.findall(r"do_make ([a-z][a-z-]*)", script))
    named |= set(re.findall(r"make --no-print-directory ([a-z][a-z-]*)", script))
    assert named and named <= targets, named - targets
    assert "menu" in targets


def test_the_double_click_starter_opens_the_menu():
    native = (REPO / "scripts" / "native.sh").read_text()
    assert "audio-to-insight.command" in native and "exec make menu" in native
    assert os.access(REPO / "scripts" / "menu.sh", os.R_OK)

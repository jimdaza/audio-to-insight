"""The commit hook and `make lint` use the same ruff (pin everything)."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_the_commit_hook_runs_the_pinned_ruff():
    pinned = re.search(
        r"^ruff==(\S+)",
        (REPO / "requirements" / "pipeline.in").read_text(),
        re.MULTILINE,
    )
    hooks = (REPO / ".pre-commit-config.yaml").read_text()
    assert pinned
    in_hooks = re.findall(r'"ruff==([^"]+)"', hooks)
    assert in_hooks and set(in_hooks) == {pinned.group(1)}
    assert "ruff-pre-commit" not in hooks  # its own, older ruff


def test_the_commit_hook_checks_the_shell_scripts():
    hooks = (REPO / ".pre-commit-config.yaml").read_text()
    assert re.search(r'"shellcheck-py==\d+(\.\d+)+"', hooks)
    assert "entry: shellcheck --severity=warning" in hooks

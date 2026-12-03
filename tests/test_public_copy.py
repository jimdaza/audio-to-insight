"""The public copy (owner, 2026-12-03): the repository stays private; the
public release is a clean copy of a tag without the internal notes, with a
short public page on data protection, and no kept document pointing at a
left-out file."""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "public_copy", REPO / "scripts/public_copy.py"
)
public_copy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(public_copy)


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    if not (REPO / "release" / "DATA-PROTECTION.md").is_file():
        # The public repository is itself such a copy: these tests check how
        # the private repository makes it, and run only there.
        pytest.skip("the public copy is made from the private repository")
    if subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, check=False
    ).returncode:
        pytest.skip("not a git copy")
    out = tmp_path_factory.mktemp("pub") / "copy"
    assert public_copy.build("HEAD", out) == []  # nothing points at a left-out file
    return out


def test_the_internal_notes_stay_out(copy):
    for path in public_copy.LEFT_OUT:
        if path == ".github":  # the public copy has its own: the check below
            continue
        assert not (copy / path).exists(), path
    assert not (copy / ".github" / "workflows" / "opencode.yml").exists()
    assert not (copy / ".github" / "opencode-ci.json").exists()


def test_the_public_copy_checks_itself_on_github(copy):
    """The full test suite and the lint run on GitHub for every push to the
    public repository, with every input pinned."""
    workflow = (copy / ".github" / "workflows" / "tests.yml").read_text()
    assert sorted(p.name for p in (copy / ".github").rglob("*") if p.is_file()) == [
        "tests.yml"
    ]
    assert (
        "requirements/test.linux.lock.txt" in workflow
        and "--require-hashes" in workflow
    )
    assert "pytest" in workflow and "ruff check" in workflow
    for line in workflow.splitlines():
        if "uses:" in line:
            assert re.search(r"@[0-9a-f]{40}\b", line), line  # pinned by commit
    rclone = re.search(
        r"SHA256_RCLONE=([0-9a-f]{64})", (REPO / "vm/Dockerfile").read_text()
    )
    assert rclone and rclone.group(1) in workflow  # the same rclone as the VM


def test_the_code_is_the_tags_byte_for_byte(copy):
    for path in ("src/audio_to_insight/pipeline.py", "Makefile", "install.sh"):
        assert (copy / path).read_bytes() == (REPO / path).read_bytes(), path


def test_data_protection_is_the_short_public_page(copy):
    text = (copy / "docs/DATA-PROTECTION.md").read_text()
    assert text == (REPO / "release/DATA-PROTECTION.md").read_text()
    assert "Legal basis" not in text and "Open questions" not in text


def test_the_readme_says_where_the_comments_point(copy):
    text = (copy / "README.md").read_text()
    assert "not part of this public copy" in text
    assert "docs/STATUS.md" not in text and "docs/OVERVIEW.md" not in text


def test_a_file_the_copy_supplies_is_no_broken_pointer(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "X.md").write_text(
        "The check is .github/workflows/tests.yml; the old one .github/x.yml.\n"
    )
    assert public_copy.problems(tmp_path) == ["docs/X.md:1: points at .github"]
    (tmp_path / "docs" / "X.md").write_text("The check: .github/workflows/tests.yml.\n")
    assert public_copy.problems(tmp_path) == []


def test_a_broken_pointer_is_refused(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "X.md").write_text("See docs/HISTORY.md for why.\n")
    assert public_copy.problems(tmp_path) == ["docs/X.md:1: points at docs/HISTORY.md"]


def test_the_vm_guide_points_at_the_public_repository(copy):
    text = (copy / "docs/VM.md").read_text()
    assert "github.com/jimdaza/audio-to-insight /srv" in text
    assert "audio-to-insight-Mac" not in text and "is private" not in text


@pytest.mark.parametrize(
    ("ref", "version", "refused"),
    [
        ("v0.9.1", "0.9.1", False),
        ("v0.9.1", "0.9.0", True),  # found on 2026-12-03, before publishing
        ("v1.0.0", "'1.0.0'", False),
        ("HEAD", "0.0.1", False),  # not a release: nothing to compare
    ],
)
def test_the_citation_names_the_released_version(tmp_path, ref, version, refused):
    (tmp_path / "CITATION.cff").write_text(f"cff-version: 1.2.0\nversion: {version}\n")
    assert (public_copy.citation_mismatch(tmp_path, ref) is not None) == refused


def test_a_push_without_a_release_cites_the_latest_published_one(tmp_path):
    """Found 2026-12-04: main said 0.9.3, a version never published."""
    (tmp_path / "CITATION.cff").write_text("cff-version: 1.2.0\nversion: 0.9.3\n")
    assert public_copy.citation_mismatch(tmp_path, "main", "v0.9.2")
    (tmp_path / "CITATION.cff").write_text("cff-version: 1.2.0\nversion: 0.9.2\n")
    assert public_copy.citation_mismatch(tmp_path, "main", "v0.9.2") is None
    # Without naming it, a push without a release is refused outright.
    assert public_copy.main(["main", str(tmp_path / "out")]) == 1

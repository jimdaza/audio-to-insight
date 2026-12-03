"""The public copy of a release (owner, 2026-12-03): make public-copy TAG=...

The repository stays private; the public release is a clean copy whose
first commit is the code of a tag. This writes that copy into a folder:
the tag's files, without the project's internal notes, with a short public
page on data protection. The code is the tag's, byte for byte.

It refuses (exit 1) when a kept document still points at a file that is
left out, naming each place, so a broken link never goes public. A list
line that only points at a left-out file (README's list of documents) is
dropped from the copy instead.
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Internal: decisions and their history, the private test list, the working
# profile, the collaborator page, the design records, the auditing setup.
LEFT_OUT = [
    "CLAUDE.md",
    "AGENTS.md",
    "opencode.json",
    ".github",
    "docs/HISTORY.md",
    "docs/BETA-CHECK.md",
    "docs/STATUS.md",
    "docs/status.html",
    "docs/OVERVIEW.md",
    "docs/design",
    "release",
]
# Public pages that replace an internal one: copy -> source in the tag.
REPLACED = {"docs/DATA-PROTECTION.md": "release/DATA-PROTECTION.md"}
# Exact text changed in the public copy only (a document that, inside
# DKFZ, points at the private repository). A text no longer found stops
# the copy, so an edit here never silently goes stale.
PUBLIC_EDITS = {
    "docs/VM.md": [
        (
            "https://github.com/jimdaza/audio-to-insight-Mac",
            "https://github.com/jimdaza/audio-to-insight",
        ),
        (
            (
                "The repository is private: git asks for a GitHub login (a personal "
                "access\ntoken with read access as the password), or use a deploy key.\n"
            ),
            "",
        ),
    ],
}
# Code comments may still name CLAUDE.md: the code stays the tag's, and the
# public README says the notes are internal. Only documents are checked.
CHECKED = (".md", ".html", ".txt", ".cff")


def _names(path: str) -> list[str]:
    """How a document may point at a left-out file."""
    name = path.rsplit("/", 1)[-1]
    return [path, name] if "." in name else [path + "/", name + "/"]


def problems(root: Path) -> list[str]:
    """Places in the copy's documents that point at a left-out file."""
    found = []
    for doc in sorted(root.rglob("*")):
        if not doc.is_file() or doc.suffix not in CHECKED:
            continue
        if "model-pack" in doc.parts or "speech-test" in doc.parts:
            continue  # third-party credits, unchanged
        for n, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            if line and line in NOTES_LEFT_OUT:
                continue  # the README's own note about the left-out notes
            for path in LEFT_OUT:
                if any(
                    re.search(rf"(?<![\w/-]){re.escape(x)}", line) for x in _names(path)
                ):
                    found.append(f"{doc.relative_to(root)}:{n}: points at {path}")
    return found


_LIST_LINE = re.compile(r"^\s*- `?([\w./-]+)`?\s+-\s")


# Said once in the public README, after its list of documents.
NOTES_LEFT_OUT = (
    "\nComments in the code refer to the project's internal decision notes\n"
    "(CLAUDE.md), which are not part of this public copy.\n"
)


def _drop_list_lines(root: Path) -> None:
    """README's list of documents: a line for a left-out file goes, and a
    note says why code comments name notes that are not here."""
    readme = root / "README.md"
    keep = []
    noted = False
    for line in readme.read_text(encoding="utf-8").splitlines(keepends=True):
        m = _LIST_LINE.match(line)
        if m and any(m.group(1) in _names(p) for p in LEFT_OUT):
            continue
        if not noted and keep and _LIST_LINE.match(keep[-1]) and not m:
            keep.append(NOTES_LEFT_OUT)
            noted = True
        keep.append(line)
    readme.write_text("".join(keep), encoding="utf-8")


_RELEASE = re.compile(r"^v(\d+\.\d+\.\d+)$")


def citation_mismatch(root: Path, ref: str) -> str | None:
    """For a release tag (vX.Y.Z): CITATION.cff must name that version, or
    "Cite this repository" and the archive would name the wrong one."""
    m = _RELEASE.match(ref)
    if not m:
        return None  # not a release tag (a test, a commit): nothing to compare
    cff = (root / "CITATION.cff").read_text(encoding="utf-8")
    found = re.search(r"^version:\s*['\"]?v?([^'\"\s]+)", cff, re.MULTILINE)
    if not found or found.group(1) != m.group(1):
        named = found.group(1) if found else "none"
        return (
            f"CITATION.cff says version {named}, the tag is {ref}: set version "
            "and date-released, merge, and tag again."
        )
    return None


def build(ref: str, out: Path) -> list[str]:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give an empty or new folder.")
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", ref],
        capture_output=True,
        check=True,
    ).stdout
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out, filter="data")
    for target, source in REPLACED.items():
        shutil.copyfile(out / source, out / target)
    for doc, edits in PUBLIC_EDITS.items():
        target = out / doc
        text = target.read_text(encoding="utf-8")
        for old, new in edits:
            if old not in text:
                raise SystemExit(
                    f"{doc}: the text to change for the public copy is gone: {old!r}"
                )
            text = text.replace(old, new)
        target.write_text(text, encoding="utf-8")
    for path in LEFT_OUT:
        target = out / path
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    _drop_list_lines(out)
    wrong = citation_mismatch(out, ref)
    return problems(out) + ([wrong] if wrong else [])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ref", help="the release tag, e.g. v0.9.0")
    p.add_argument("out", type=Path, help="an empty or new folder")
    args = p.parse_args(argv)
    found = build(args.ref, args.out)
    if found:
        print("Not ready to publish:")
        print("\n".join(f"  {f}" for f in found))
        return 1
    print(f"Public copy of {args.ref} in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

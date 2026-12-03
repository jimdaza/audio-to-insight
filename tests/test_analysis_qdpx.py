from __future__ import annotations

import zipfile
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

import pytest

from analysis.qdpx import NS, Code, Coding, Document, Project, write_qdpx

TEXT = "Line one about clinics.\nLine two about the NGO.\n"
WHEN = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def project(**kw):
    base = {
        "name": "P",
        "coder": "AI-test",
        "reviewer": "Jimmy",
        "category": "AI suggestions (test)",
        "codes": [Code("Clinics", "about clinics"), Code("NGO", "")],
        "documents": [
            Document(
                "ID1_REC001",
                TEXT,
                "summary",
                [Coding("Clinics", 0, 23), Coding("NGO", 24, 47)],
            )
        ],
        "description": "run record",
        "created": WHEN,
    }
    base.update(kw)
    return Project(**base)


def q(tag):
    return f"{{{NS}}}{tag}"


def read(path):
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        root = ET.fromstring(zf.read("project.qde"))
        files = {n: zf.read(n) for n in names if n.startswith("Sources/")}
    return names, root, files


def test_structure_and_offsets(tmp_path):
    out = tmp_path / "p.qdpx"
    write_qdpx(project(), out)
    names, root, files = read(out)
    assert "project.qde" in names
    (raw,) = files.values()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    text = raw.decode("utf-8")
    sels = root.iter(q("PlainTextSelection"))
    assert [
        text[int(s.get("startPosition")) : int(s.get("endPosition"))] for s in sels
    ] == [
        "Line one about clinics.",
        "Line two about the NGO.",
    ]


def test_reviewer_is_first_user_and_ai_owns_codings(tmp_path):
    out = tmp_path / "p.qdpx"
    write_qdpx(project(), out)
    _, root, _ = read(out)
    users = [(u.get("name"), u.get("guid")) for u in root.find(q("Users"))]
    assert users[0][0] == "Jimmy" and users[1][0] == "AI-test"
    ai_guid = users[1][1]
    for coding in root.iter(q("Coding")):
        assert coding.get("creatingUser") == ai_guid


def test_codes_sit_in_a_non_codable_category(tmp_path):
    out = tmp_path / "p.qdpx"
    write_qdpx(project(), out)
    _, root, _ = read(out)
    (category,) = root.find(q("CodeBook")).find(q("Codes"))
    assert category.get("isCodable") == "false"
    assert [c.get("name") for c in category.findall(q("Code"))] == ["Clinics", "NGO"]


def test_same_input_same_bytes(tmp_path):
    write_qdpx(project(), tmp_path / "a.qdpx")
    write_qdpx(project(), tmp_path / "b.qdpx")
    assert (tmp_path / "a.qdpx").read_bytes() == (tmp_path / "b.qdpx").read_bytes()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"reviewer": ""}, "reviewer"),
        ({"reviewer": "AI-test"}, "reviewer"),
        (
            {"documents": [Document("d", TEXT, "", [Coding("Nope", 0, 5)])]},
            "unknown code",
        ),
        ({"documents": [Document("d", TEXT, "", [Coding("NGO", 5, 999)])]}, "outside"),
        ({"codes": [Code("A"), Code("A")]}, "duplicate"),
    ],
)
def test_invalid_projects_are_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        write_qdpx(project(**change), tmp_path / "x.qdpx")


def test_text_with_windows_line_endings_is_refused(tmp_path):
    bad = project(documents=[Document("d", "a\r\nb\n", "", [])])
    with pytest.raises(ValueError, match="line endings"):
        write_qdpx(bad, tmp_path / "x.qdpx")

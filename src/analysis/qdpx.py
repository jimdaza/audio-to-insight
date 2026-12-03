"""Write a REFI-QDA project (.qdpx) that QualCoder imports.

A .qdpx is a zip holding `project.qde` (XML, namespace urn:QDA-XML:project:1.0)
and a `Sources/` folder with one UTF-8 text file per document. Codings are
PlainTextSelection elements with character offsets into those text files.

Written to match what QualCoder's importer (refi.py) reads:
  - text files are UTF-8 without a byte-order mark and with \n line endings,
    because QualCoder takes offsets into the file as Python reads it;
  - the AI is a User; codings name it as creatingUser, so in QualCoder its
    codes belong to that coder and stay apart from human coding;
  - the human reviewer is the FIRST User, because QualCoder switches its
    current coder to the first user on import;
  - a category is a Code with isCodable="false"; codes inside it are codable.

GUIDs are derived from content (uuid5), so the same input always produces the
same project: runs are reproducible and diffable.
"""

from __future__ import annotations

import io
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

NS = "urn:QDA-XML:project:1.0"
_GUID_NAMESPACE = uuid.UUID("6f1d2a8e-3c55-4b7a-9a4e-0f6b2c1d9e07")
_FIXED_ZIP_TIME = (2025, 1, 1, 0, 0, 0)


def guid(*parts: str) -> str:
    return str(uuid.uuid5(_GUID_NAMESPACE, "\x1f".join(parts)))


@dataclass
class Code:
    name: str
    description: str = ""


@dataclass
class Coding:
    code: str  # Code.name
    start: int
    end: int
    memo: str = ""


@dataclass
class Document:
    name: str
    text: str
    description: str = ""  # shown as the document memo in QualCoder
    codings: list[Coding] = field(default_factory=list)


@dataclass
class Project:
    name: str
    coder: str  # e.g. "AI-gemma4-26b"
    category: str  # parent category for every AI code, e.g. "AI suggestions (gemma4)"
    codes: list[Code]
    documents: list[Document]
    description: str = ""  # project memo: model, prompts, settings
    # The human who will review in QualCoder. Listed FIRST among the users:
    # QualCoder makes the first user its current coder after import, and the
    # reviewer's own coding must never be saved under the AI's name.
    reviewer: str = ""
    created: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _q(tag: str) -> str:
    return f"{{{NS}}}{tag}"


def _validate(project: Project) -> None:
    names = [c.name for c in project.codes]
    if len(set(names)) != len(names):
        raise ValueError("duplicate code names")
    known = set(names)
    doc_names = [d.name for d in project.documents]
    if len(set(doc_names)) != len(doc_names):
        raise ValueError("duplicate document names")
    for doc in project.documents:
        for c in doc.codings:
            if c.code not in known:
                raise ValueError(f"coding refers to unknown code {c.code!r}")
            if not (0 <= c.start < c.end <= len(doc.text)):
                raise ValueError(
                    f"coding {c.start}-{c.end} outside document {doc.name!r}"
                )


def build_xml(project: Project) -> tuple[bytes, dict[str, str]]:
    """Return (project.qde bytes, {source file name: text})."""
    _validate(project)
    stamp = project.created.strftime("%Y-%m-%dT%H:%M:%SZ")
    user = guid("user", project.coder)
    if not project.reviewer or project.reviewer == project.coder:
        raise ValueError("a reviewer name, different from the AI coder, is required")
    ET.register_namespace("", NS)

    root = ET.Element(
        _q("Project"),
        {
            "name": project.name,
            "origin": "audio-to-insight AI coding",
            "creatingUserGUID": user,
            "creationDateTime": stamp,
        },
    )
    users = ET.SubElement(root, _q("Users"))
    ET.SubElement(
        users,
        _q("User"),
        {"guid": guid("user", project.reviewer), "name": project.reviewer},
    )
    ET.SubElement(users, _q("User"), {"guid": user, "name": project.coder})

    codebook = ET.SubElement(root, _q("CodeBook"))
    codes_el = ET.SubElement(codebook, _q("Codes"))
    category = ET.SubElement(
        codes_el,
        _q("Code"),
        {
            "guid": guid("category", project.category),
            "name": project.category,
            "isCodable": "false",
        },
    )
    code_guid = {}
    for code in project.codes:
        code_guid[code.name] = guid("code", project.category, code.name)
        el = ET.SubElement(
            category,
            _q("Code"),
            {"guid": code_guid[code.name], "name": code.name, "isCodable": "true"},
        )
        if code.description:
            ET.SubElement(el, _q("Description")).text = code.description

    sources_el = ET.SubElement(root, _q("Sources"))
    files: dict[str, str] = {}
    for doc in project.documents:
        source_guid = guid("source", doc.name)
        files[f"{source_guid}.txt"] = doc.text
        source = ET.SubElement(
            sources_el,
            _q("TextSource"),
            {
                "guid": source_guid,
                "name": doc.name,
                "plainTextPath": f"internal://{source_guid}.txt",
                "creatingUser": user,
                "creationDateTime": stamp,
            },
        )
        if doc.description:
            ET.SubElement(source, _q("Description")).text = doc.description
        for c in sorted(doc.codings, key=lambda c: (c.start, c.end, c.code)):
            sel = ET.SubElement(
                source,
                _q("PlainTextSelection"),
                {
                    "guid": guid(
                        "selection", doc.name, c.code, str(c.start), str(c.end)
                    ),
                    "name": doc.text[c.start : c.end][:60],
                    "startPosition": str(c.start),
                    "endPosition": str(c.end),
                    "creatingUser": user,
                    "creationDateTime": stamp,
                },
            )
            if c.memo:
                ET.SubElement(sel, _q("Description")).text = c.memo
            coding = ET.SubElement(
                sel,
                _q("Coding"),
                {
                    "guid": guid("coding", doc.name, c.code, str(c.start), str(c.end)),
                    "creatingUser": user,
                    "creationDateTime": stamp,
                },
            )
            ET.SubElement(coding, _q("CodeRef"), {"targetGUID": code_guid[c.code]})

    if project.description:
        ET.SubElement(root, _q("Description")).text = project.description

    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return xml, files


def write_qdpx(project: Project, path) -> None:
    """Write the .qdpx zip. Text files: UTF-8, no BOM, \n line endings."""
    xml, files = build_xml(project)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo("project.qde", _FIXED_ZIP_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, xml)
        for name, text in sorted(files.items()):
            if "\r" in text or text.startswith("\ufeff"):
                raise ValueError(f"{name}: text must use \\n line endings and no BOM")
            info = zipfile.ZipInfo(f"Sources/{name}", _FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, text.encode("utf-8"))
    with open(path, "wb") as handle:
        handle.write(buf.getvalue())

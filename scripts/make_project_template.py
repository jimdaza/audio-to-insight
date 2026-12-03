#!/usr/bin/env python3
"""Build templates/Project_Template.zip from audio_to_insight.layout.

The zip is the standard project skeleton: empty folders plus a README.txt in
each saying what goes there. Hand it to a project team: unzip, rename the top
folder to the project name, upload to Nextcloud.

The output is byte-for-byte reproducible (fixed timestamps, sorted entries),
so tests/test_layout.py can check the committed zip still matches the layout.

Usage:  python3 scripts/make_project_template.py [output.zip]
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from audio_to_insight import layout

TOP = "Project_Template"
DEFAULT_OUT = REPO / "templates" / f"{TOP}.zip"
FIXED_TIME = (2025, 1, 1, 0, 0, 0)


def build() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in ["", *layout.all_dirs()]:
            folder = f"{TOP}/{rel}/" if rel else f"{TOP}/"
            info = zipfile.ZipInfo(folder, date_time=FIXED_TIME)
            info.external_attr = (0o40755 << 16) | 0x10
            zf.writestr(info, b"")
            readme = layout.READMES.get(rel)
            if readme:
                info = zipfile.ZipInfo(folder + layout.README_NAME, FIXED_TIME)
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                # CRLF so the README also reads cleanly in Windows Notepad.
                # UTF-8: the reviewer READMEs carry German text with umlauts.
                zf.writestr(info, readme.replace("\n", "\r\n").encode("utf-8"))
            if not rel:
                # The marker that makes this folder a project. LF line
                # endings: it is read by the pipeline, not by people.
                info = zipfile.ZipInfo(f"{TOP}/{layout.MARKER_NAME}", FIXED_TIME)
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, layout.MARKER_TEXT.encode("ascii"))
    return buf.getvalue()


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build())
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

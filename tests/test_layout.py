"""Tests for the standard project layout and the template zip built from it.

The zip is what project teams unzip to create a project, so it must match the
layout the pipeline checks for, and must never carry anything but the empty
skeleton and its READMEs.
"""

from __future__ import annotations

import importlib.util
import io
import zipfile
from pathlib import Path

from audio_to_insight import layout

REPO = Path(__file__).resolve().parent.parent
ZIP_PATH = REPO / "templates" / "Project_Template.zip"


def _builder():
    spec = importlib.util.spec_from_file_location(
        "make_project_template", REPO / "scripts" / "make_project_template.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTemplateZip:
    def test_committed_zip_matches_layout(self):
        # If this fails, layout.py changed: run
        #   python3 scripts/make_project_template.py
        assert ZIP_PATH.read_bytes() == _builder().build()

    def test_zip_holds_only_folders_and_readmes(self):
        # Guards against participant data ever being slipped into the template.
        with zipfile.ZipFile(ZIP_PATH) as zf:
            for name in zf.namelist():
                assert (
                    name.endswith(("/", "/README.txt"))
                    or name == f"Project_Template/{layout.MARKER_NAME}"
                ), name

    def test_zip_carries_the_project_marker(self):
        with zipfile.ZipFile(ZIP_PATH) as zf:
            text = zf.read(f"Project_Template/{layout.MARKER_NAME}").decode("ascii")
        assert text == layout.MARKER_TEXT

    def test_every_layout_folder_is_in_the_zip(self):
        with zipfile.ZipFile(ZIP_PATH) as zf:
            names = set(zf.namelist())
        for rel in layout.FOLDERS.values():
            assert f"Project_Template/{rel}/" in names

    def test_every_folder_has_a_readme(self):
        with zipfile.ZipFile(io.BytesIO(_builder().build())) as zf:
            names = set(zf.namelist())
        for rel in ["", *layout.all_dirs()]:
            prefix = f"Project_Template/{rel}/" if rel else "Project_Template/"
            assert prefix + "README.txt" in names

    def test_readmes_are_utf8_and_working_on_is_bilingual(self):
        for text in layout.READMES.values():
            text.encode("utf-8")
        working_on = layout.READMES["Transcriptions/Working_On"]
        assert "_CORRECTED" in working_on
        assert "Vielen Dank" in working_on and "\u00dcbersetzung" in working_on

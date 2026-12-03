"""Tests for the reviewer DOCX.

The thing that matters most here is that a transcript produced with a fallback
says so. A document that silently shows one speaker because diarization failed
would mislead the reviewer and, downstream, the analysis.
"""

from __future__ import annotations

import json

from docx import Document
from docx.oxml.ns import qn

from audio_to_insight import docx_export

SEGMENTS = {
    "language": "de",
    "segments": [
        {
            "start": 0.0,
            "end": 4.2,
            "speaker": "SPEAKER_00",
            "text": "Guten Tag, vielen Dank fuer Ihre Zeit.",
        },
        {
            "start": 4.2,
            "end": 9.9,
            "speaker": "SPEAKER_01",
            "text": "Gerne. Ich erzaehle Ihnen davon.",
        },
        {
            "start": 9.9,
            "end": 14.0,
            "speaker": "SPEAKER_00",
            "text": "Wann sind Sie angekommen?",
        },
    ],
}


def _write_json(tmp_path, data=None):
    path = tmp_path / "REC001.json"
    path.write_text(json.dumps(data or SEGMENTS), encoding="utf-8")
    return path


def _text(path):
    return "\n".join(p.text for p in Document(str(path)).paragraphs)


class TestContent:
    def test_all_segments_appear(self, tmp_path):
        out = docx_export.write(_write_json(tmp_path), tmp_path / "out.docx")
        body = _text(out)
        for segment in SEGMENTS["segments"]:
            assert segment["text"] in body

    def test_timestamps_are_rendered(self, tmp_path):
        out = docx_export.write(_write_json(tmp_path), tmp_path / "out.docx")
        assert "00:00:00" in _text(out)

    def test_speaker_changes_are_marked(self, tmp_path):
        out = docx_export.write(_write_json(tmp_path), tmp_path / "out.docx")
        body = _text(out)
        assert "SPEAKER_00" in body
        assert "SPEAKER_01" in body

    def test_empty_segments_are_skipped(self, tmp_path):
        data = {
            "language": "de",
            "segments": [
                {"start": 0, "end": 1, "speaker": "S0", "text": "   "},
                {"start": 1, "end": 2, "speaker": "S0", "text": "real text"},
            ],
        }
        out = docx_export.write(_write_json(tmp_path, data), tmp_path / "out.docx")
        assert "real text" in _text(out)


class TestProvenance:
    def test_model_and_compute_type_recorded(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"model": "large-v3", "compute_type": "int8"},
        )
        body = _text(out)
        assert "large-v3" in body
        assert "int8" in body

    def test_source_file_recorded(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"source_file": "ID1/REC001.m4a"},
        )
        assert "ID1/REC001.m4a" in _text(out)

    def test_pipeline_version_recorded(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"git_sha": "abc1234"},
        )
        assert "abc1234" in _text(out)


class TestHonestyAboutFallbacks:
    def test_missing_diarization_is_announced(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"diarized": False, "aligned": True},
        )
        body = _text(out)
        assert "diarization was NOT applied" in body

    def test_missing_alignment_is_announced(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"diarized": True, "aligned": False},
        )
        assert "alignment was NOT applied" in _text(out)

    def test_fallback_reason_is_shown(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={
                "aligned": False,
                "fallback_reason": "no alignment model for gn",
            },
        )
        assert "no alignment model for gn" in _text(out)

    def test_clean_run_has_no_warning(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"diarized": True, "aligned": True},
        )
        assert "NOT applied" not in _text(out)


class TestReviewerInstruction:
    def test_note_is_short_and_kind(self):
        # Owner's request: reviewers know the de-identification step; the
        # note only asks for the rename, politely.
        english, german = docx_export.reviewer_note("x_CORRECTED.docx")
        assert "please" in english and "Thank you" in english
        assert "bitte" in german and "Vielen Dank" in german
        assert len(english) < 250 and len(german) < 250
        assert "identifier" not in english


class TestProjectAwareness:
    def test_project_is_recorded(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"project": "Beta Study"},
        )
        assert "Beta Study" in _text(out)


class TestCorrectedConvention:
    """Owner's decision: review status is the file name, in every project; no
    Ready_to_Translate folder. The note is in English and German."""

    def test_asks_for_the_exact_corrected_name_in_both_languages(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path), tmp_path / "ID1_REC001_transcript.docx"
        )
        body = _text(out)
        assert body.count("ID1_REC001_transcript_CORRECTED.docx") == 2
        assert "Ready_to_Translate" not in body
        assert "keep it in this folder" in body
        assert "lassen Sie sie in diesem Ordner" in body


class TestRightToLeft:
    def _paragraphs(self, path):
        return Document(str(path)).paragraphs

    def test_arabic_body_is_right_to_left(self, tmp_path):
        data = {
            "language": "ar",
            "segments": [
                {
                    "speaker": "SPEAKER_00",
                    "start": 0,
                    "end": 2,
                    "text": "\u0645\u0631\u062d\u0628\u0627",
                }
            ],
        }
        out = docx_export.write(_write_json(tmp_path, data), tmp_path / "ar.docx")
        body = next(
            p
            for p in self._paragraphs(out)
            if "\u0645\u0631\u062d\u0628\u0627" in p.text
        )
        assert body._p.pPr.find(qn("w:bidi")) is not None
        # No explicit alignment: Word reads "right" in a right-to-left
        # paragraph as its end, the left margin. Without one it starts right.
        assert body.alignment is None
        assert body._p.pPr.find(qn("w:jc")) is None
        stamp, text = body.runs[0], body.runs[1]
        assert stamp.text == (
            "\u200e[\u200e00:00:00\u200e - \u200e00:00:02\u200e]\u200e "
        )
        # Word has no glyph for the isolates: it showed them as boxes.
        assert not set("\u2066\u2067\u2068\u2069") & set(stamp.text)
        assert stamp._r.rPr is None or stamp._r.rPr.find(qn("w:rtl")) is None
        assert text._r.rPr.find(qn("w:rtl")) is not None
        speaker = next(p for p in self._paragraphs(out) if p.text == "SPEAKER_00")
        assert speaker._p.pPr.find(qn("w:bidi")) is not None
        assert speaker.alignment is None
        # The header and the reviewer note stay left to right.
        first = self._paragraphs(out)[0]
        assert first._p.pPr is None or first._p.pPr.find(qn("w:bidi")) is None

    def test_left_to_right_languages_unchanged(self, tmp_path):
        out = docx_export.write(_write_json(tmp_path), tmp_path / "en.docx")
        for p in self._paragraphs(out):
            assert p._p.pPr is None or p._p.pPr.find(qn("w:bidi")) is None
            assert "\u200e" not in p.text

    def test_arabic_transcript_still_scores(self, tmp_path):
        """make wer and make score read the timestamps through the marks."""
        from audio_to_insight import score

        data = {
            "language": "ar",
            "segments": [
                {
                    "speaker": "SPEAKER_00",
                    "start": 62,
                    "end": 65,
                    "text": "\u0645\u0631\u062d\u0628\u0627",
                },
                {
                    "speaker": "SPEAKER_01",
                    "start": 66,
                    "end": 70,
                    "text": "\u0634\u0643\u0631\u0627",
                },
            ],
        }
        out = docx_export.write(_write_json(tmp_path, data), tmp_path / "ar.docx")
        assert score.read_lines(out) == [
            (62, "\u0645\u0631\u062d\u0628\u0627"),
            (66, "\u0634\u0643\u0631\u0627"),
        ]

    def test_rtl_codes(self):
        assert docx_export.is_rtl("ar") and docx_export.is_rtl("FA")
        assert not docx_export.is_rtl("de") and not docx_export.is_rtl(None)


class TestCutOffNote:
    def test_missing_text_is_announced_with_the_chunk_length(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path),
            tmp_path / "out.docx",
            provenance={"chunk_size": 30, "cut_off_segments": 37, "asr_segments": 92},
        )
        body = _text(out)
        assert "Audio chunks: 30 s" in body
        assert "TEXT IS MISSING: in 37 of 92 passages" in body

    def test_no_note_without_cut_offs(self, tmp_path):
        out = docx_export.write(
            _write_json(tmp_path), tmp_path / "out.docx", provenance={"chunk_size": 10}
        )
        assert "TEXT IS MISSING" not in _text(out)


def _styles(path, start):
    """(text, bold, size, color) of every run from the paragraph `start` on."""
    doc = Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs]
    first = paragraphs.index(start)
    return [
        [
            (r.bold, r.font.size, r.font.color.rgb, p.paragraph_format.space_before)
            for r in p.runs
        ]
        for p in doc.paragraphs[first:]
        if p.text
    ]


def test_the_translation_is_laid_out_like_the_transcript(tmp_path):
    """One paragraph layout for both DOCX files (docx_export's helpers): the
    translated file's speaker and timestamped lines look exactly like the
    reviewer's, and neither writer styles a run by itself."""
    from collections import Counter
    from pathlib import Path

    from audio_to_insight import translate

    source = tmp_path / "s.json"
    source.write_text(json.dumps(SEGMENTS))
    transcript = docx_export.write(source, tmp_path / "t.docx")
    unit = translate.Unit
    stamps = ["[00:00:00 - 00:00:04]", "[00:00:04 - 00:00:09]", "[00:00:09 - 00:00:14]"]
    units = []
    speaker = None
    for seg, stamp in zip(SEGMENTS["segments"], stamps, strict=True):
        if seg["speaker"] != speaker:
            speaker = seg["speaker"]
            units.append(unit("speaker", speaker))
        units.append(unit("line", seg["text"], stamp, "english"))
    result = translate.Result(
        translate.Source(Path("t_CORRECTED.docx"), "0" * 40, "de", units),
        "de",
        "dkfz",
        "m",
        flagged=Counter(),
    )
    translated = translate.write_docx(result, tmp_path / "t_TRANSLATED.docx", "x")
    assert _styles(translated, "SPEAKER_00") == _styles(transcript, "SPEAKER_00")

    for module in (docx_export, translate):
        text = Path(module.__file__).read_text(encoding="utf-8")
        writer = text[
            text.index("def write" if module is docx_export else "def write_docx") :
        ]
        assert ".add_run(" not in writer, module.__name__

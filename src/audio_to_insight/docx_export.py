"""WhisperX JSON to a reviewer-facing DOCX.

Derived from the original json_to_docx.py, with three changes:

  1. A provenance header. The reviewer, and later the thesis, needs to know
     which model produced this, at what compute type, in what language, and
     whether diarization and alignment actually ran. Without that, a corrected
     transcript cannot be attributed to a pipeline version.
  2. Honest labelling when a fallback fired. If diarization was skipped the
     document says so at the top, rather than silently showing one speaker.
  3. Speaker labels are rendered as editable plain text. Reviewers routinely
     need to replace SPEAKER_00 with "Interviewer", and the original styling
     made that awkward.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml import OxmlElement
from docx.shared import Pt, RGBColor

logger = logging.getLogger(__name__)

INK = RGBColor(0x16, 0x28, 0x3D)
MUTED = RGBColor(0x6B, 0x7A, 0x8D)
SPEAKER = RGBColor(0x00, 0x33, 0x99)
WARNING = RGBColor(0xC0, 0x39, 0x2B)


# Whisper language codes written right to left. The transcript body of these
# is laid out right to left in the DOCX; the English header stays as it is.
RTL_LANGUAGES = {"ar", "fa", "he", "ur", "ps", "yi", "sd", "ug"}


def is_rtl(language: str | None) -> bool:
    return (language or "").lower() in RTL_LANGUAGES


# Left-to-right marks (U+200E) around every non-digit part of the timestamp:
# inside a right-to-left paragraph it keeps its left-to-right order,
# "[00:01:02 - 00:01:05]", instead of the two times being reversed and the
# brackets mirrored. Not the Unicode isolates (U+2066, U+2069), which the
# first fix used: Word has no glyph for them and showed them as boxes (owner,
# 2026-10-12). Word draws U+200E as nothing; score.read_lines removes it.
LRM = "\u200e"
_NOT_DIGITS = re.compile(r"([^0-9:]+)")


def ltr_timestamp(times: str) -> str:
    """ "[00:01:02 - 00:01:05]" marked to stay left to right in RTL text."""
    return _NOT_DIGITS.sub(rf"{LRM}\1{LRM}", times)


def _right_to_left(para, *runs) -> None:
    """Mark a paragraph and its runs right to left. No alignment is set: a
    right-to-left paragraph starts at the right margin by itself, and Word
    reads an explicit "right" in such a paragraph as its end, the LEFT
    margin (the earlier code set it, and Arabic came out left-aligned)."""
    ppr = para._p.get_or_add_pPr()
    ppr.append(OxmlElement("w:bidi"))
    for run in runs:
        rpr = run._r.get_or_add_rPr()
        rpr.append(OxmlElement("w:rtl"))


def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# --- the one paragraph layout ---------------------------------------------
# The reviewer DOCX and the translated DOCX are made from these helpers, so
# both look the same and a change of style is made once.


def title(doc: Document, text: str) -> None:
    heading = doc.add_heading(text, level=1)
    heading.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER


def meta_line(doc: Document, label: str, value: str) -> None:
    """One header line: "Label: value", small and muted."""
    para = doc.add_paragraph()
    para.paragraph_format.space_after = Pt(0)
    run = para.add_run(f"{label}: ")
    run.bold = True
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    run = para.add_run(value)
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED


def note(
    doc: Document,
    text: str,
    *,
    warning: bool = False,
    italic: bool = False,
    bold: bool = False,
    size: int = 9,
) -> None:
    """A note in the header: muted, or in the warning color."""
    run = doc.add_paragraph().add_run(text)
    if italic:  # set only when wanted: False would be written into the file
        run.italic = True
    if bold:
        run.bold = True
    run.font.size = Pt(size)
    run.font.color.rgb = WARNING if warning else MUTED


def speaker_line(doc: Document, speaker: str, *, rtl: bool = False) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.space_before = Pt(10)
    run = para.add_run(speaker)
    run.bold = True
    run.font.size = Pt(12)
    run.font.color.rgb = SPEAKER
    if rtl:
        _right_to_left(para)


def transcript_line(
    doc: Document,
    stamp: str,
    text: str,
    *,
    flag: str | None = None,
    rtl: bool = False,
) -> None:
    """The timestamp (muted), an optional check marker (warning color), the
    text. In a right-to-left transcript the timestamp stays left to right."""
    para = doc.add_paragraph()
    if stamp:
        if rtl:
            stamp = ltr_timestamp(stamp)
        run = para.add_run(f"{stamp} ")
        run.font.size = Pt(9)
        run.font.color.rgb = MUTED
    if flag:
        run = para.add_run(flag)
        run.font.size = Pt(9)
        run.font.color.rgb = WARNING
    body = para.add_run(text)
    body.font.size = Pt(11)
    body.font.color.rgb = INK
    if rtl:
        _right_to_left(para, body)


def reviewer_note(corrected_name: str) -> tuple[str, str]:
    """A short, friendly note for the reviewer, in English and German."""
    english = (
        "When you have finished reviewing, please rename this file to "
        f"{corrected_name} and keep it in this folder. That way everyone can "
        "see it is ready for translation. Thank you!"
    )
    german = (
        "Wenn Sie mit der Durchsicht fertig sind, benennen Sie diese Datei "
        f"bitte in {corrected_name} um und lassen Sie sie in diesem Ordner. So "
        "sehen alle, dass sie bereit zur \u00dcbersetzung ist. Vielen Dank!"
    )
    return english, german


def write(
    json_path: str | Path,
    docx_path: str | Path,
    *,
    provenance: dict[str, Any] | None = None,
    reviewer_name: str | None = None,
) -> Path:
    """Convert a WhisperX JSON transcript into a DOCX for review.

    `reviewer_name`: the file's name in Working_On, which the reviewer note
    builds the _CORRECTED name from. The local file carries the engine's
    ending (REC001_transcript.w.docx); the reviewer's does not."""
    json_path = Path(json_path)
    docx_path = Path(docx_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    provenance = provenance or {}

    doc = Document()

    title(doc, "Interview transcript")

    # --- provenance ----------------------------------------------------------
    if provenance.get("project"):
        meta_line(doc, "Project", provenance["project"])
    meta_line(doc, "Source", provenance.get("source_file", json_path.stem))
    meta_line(
        doc, "Generated", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )
    meta_line(
        doc,
        "Model",
        f"{provenance.get('model', 'unknown')} "
        f"({provenance.get('compute_type', 'unknown')})",
    )
    if provenance.get("engine"):
        meta_line(doc, "Engine", str(provenance["engine"]))
    meta_line(doc, "Language detected", str(data.get("language", "unknown")))
    if provenance.get("language_id"):
        # Before transcription, from the audio (VoxLingua107 and Whisper):
        # it chose the engine. UNCERTAIN means they disagreed.
        meta_line(doc, "Language check", str(provenance["language_id"]))
    if provenance.get("audio_seconds"):
        meta_line(
            doc,
            "Duration",
            format_timestamp(float(provenance["audio_seconds"])),
        )
    if provenance.get("git_sha"):
        meta_line(doc, "Pipeline version", str(provenance["git_sha"]))
    if provenance.get("chunk_size"):
        meta_line(doc, "Audio chunks", f"{provenance['chunk_size']} s")

    # --- honest caveats ------------------------------------------------------
    diarized = provenance.get("diarized", True)
    aligned = provenance.get("aligned", True)
    cut_off = provenance.get("cut_off_segments") or 0

    if not diarized or not aligned or cut_off:
        doc.add_paragraph()
        note(doc, "Note on this transcript", warning=True, bold=True, size=10)
        if not diarized:
            note(
                doc,
                "Speaker diarization was NOT applied. All text is unattributed; "
                "speaker labels below are absent or unreliable.",
                warning=True,
            )
        if cut_off:
            note(
                doc,
                f"TEXT IS MISSING: in {cut_off} of "
                f"{provenance.get('asr_segments') or '?'} passages the speech "
                "model stopped writing part way (its length limit). Listen to "
                "the audio for the missing parts; passages ending in a broken "
                "character are among them.",
                warning=True,
            )
        if not aligned:
            note(
                doc,
                "Word-level alignment was NOT applied (see the reason below). "
                "Timestamps are segment-level and approximate.",
                warning=True,
            )
        if provenance.get("fallback_reason"):
            note(doc, f"Reason: {provenance['fallback_reason']}")

    # --- reviewer instructions, English and German --------------------------
    # Review status lives in the file name (owner's decision): no folder moves.
    shown = Path(reviewer_name) if reviewer_name else docx_path
    corrected = f"{shown.stem}_CORRECTED{shown.suffix}"
    for text in reviewer_note(corrected):
        doc.add_paragraph()
        note(doc, text, italic=True)

    doc.add_paragraph()

    # --- body ----------------------------------------------------------------
    current_speaker: str | None = None
    segments = data.get("segments", [])
    rtl = is_rtl(data.get("language"))

    for segment in segments:
        speaker = segment.get("speaker", "UNKNOWN")
        text = (segment.get("text") or "").strip()
        if not text:
            continue
        if speaker != current_speaker:
            current_speaker = speaker
            speaker_line(doc, speaker, rtl=rtl)
        start = format_timestamp(segment.get("start", 0))
        end = format_timestamp(segment.get("end", 0))
        transcript_line(doc, f"[{start} - {end}]", text, rtl=rtl)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    logger.info("Wrote %s (%d segments)", docx_path.name, len(segments))
    return docx_path

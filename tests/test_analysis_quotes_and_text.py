from __future__ import annotations

from docx import Document as DocxDocument

from analysis.quotes import MIN_QUOTE_CHARS, locate, split_chunks

TEXT = (
    "Interviewer: How did you find a doctor?\n"
    "Participant: The NGO helped me. Without them I would have nothing.\n"
    "\u00dcber die Grenze kam ich im Winter \u2014 es war \u201ekalt\u201c.\n"
)


class TestLocate:
    def test_exact(self):
        s, e = locate("The NGO helped me.", TEXT)
        assert TEXT[s:e] == "The NGO helped me."

    def test_tolerates_case_whitespace_and_typography(self):
        s, e = locate("the ngo   helped me.  without THEM i would", TEXT)
        assert TEXT[s:e] == "The NGO helped me. Without them I would"

    def test_maps_back_to_original_characters(self):
        s, e = locate("die grenze kam ich im winter - es war", TEXT)
        assert TEXT[s:e] == "die Grenze kam ich im Winter \u2014 es war"

    def test_invented_quote_is_rejected(self):
        assert locate("The doctor refused to see me at all.", TEXT) is None

    def test_paraphrase_is_rejected(self):
        assert locate("An NGO was helping me.", TEXT) is None

    def test_too_short_is_rejected(self):
        assert locate("NGO", TEXT) is None
        assert MIN_QUOTE_CHARS > 3


class TestChunks:
    def test_chunks_cover_text_with_correct_offsets(self):
        text = "".join(f"Paragraph {i} " + "word " * 30 + "\n" for i in range(40))
        chunks = split_chunks(text, 1000)
        assert len(chunks) > 1
        assert "".join(c for _, c in chunks) == text
        for offset, chunk in chunks:
            assert text[offset : offset + len(chunk)] == chunk
            assert len(chunk) <= 1000

    def test_long_paragraph_is_split(self):
        text = "Sentence number one. " * 200 + "\n"
        chunks = split_chunks(text, 500)
        assert "".join(c for _, c in chunks) == text
        assert all(len(c) <= 500 for _, c in chunks)


def test_one_docx_reader_in_document_order(tmp_path):
    """WER, translation and coding read a DOCX the same way (score.docx_lines):
    in document order, a table row as one line. WER's own reader once read
    every paragraph before every table."""
    from audio_to_insight import score, translate

    doc = DocxDocument()
    doc.add_paragraph("[00:00:01 - 00:00:02] First paragraph.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "[00:00:03 - 00:00:04]"
    table.cell(0, 1).text = "In a table."
    doc.add_paragraph("[00:00:05 - 00:00:06] Last paragraph.")
    path = tmp_path / "x_CORRECTED.docx"
    doc.save(path)
    assert [t for t, _ in score.docx_lines(path)] == [
        "[00:00:01 - 00:00:02] First paragraph.",
        "[00:00:03 - 00:00:04] In a table.",
        "[00:00:05 - 00:00:06] Last paragraph.",
    ]
    assert [text for _, text in score.read_lines(path)] == [
        "First paragraph.",
        "In a table.",
        "Last paragraph.",
    ]
    assert [u.text for u in translate.read_source(path).units] == [
        "First paragraph.",
        "In a table.",
        "Last paragraph.",
    ]


def test_a_letter_that_lower_cases_to_two_keeps_offsets_right():
    from analysis.quotes import locate

    dotted_i, left, right = chr(0x130), chr(0x201C), chr(0x201D)
    text = (
        f"In {dotted_i}stanbul, then Ankara was {left}really great{right} for us here."
    )
    start, end = locate('then ankara was "really great" for us', text)
    assert text[start:end] == f"then Ankara was {left}really great{right} for us"

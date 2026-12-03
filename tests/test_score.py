"""score.py: language-aware scoring for choosing a speech engine."""

import pytest
from docx import Document

from audio_to_insight import score

KA_REF = "[00:00:01 - 00:00:05] გამარჯობათ, ინტერვიუში მონაწილეობისთვის მადლობა."


def test_georgian_normalization():
    # Mtavruli capitals map to Mkhedruli; punctuation, Latin, digits go.
    assert score.normalize("Გამ! abc 12", "ka") == "გამ"
    # Bracketed interpreter notes are removed.
    assert score.normalize("ა [note ბ] გ", "ka") == "ა გ"


def test_arabic_normalization():
    # Diacritics and tatweel go; alef forms, alef maqsura, ta marbuta unify.
    assert score.normalize("أَـلى ة", "ar") == ("الي ه")


def test_identical_is_zero_and_truncation_shows_as_deletions():
    full = score.score(KA_REF, KA_REF, "ka")
    assert full["cer"] == 0 and full["wer"] == 0 and full["deletion_rate"] == 0
    cut = score.score(KA_REF, "გამარჯობათ, ინტ�", "ka")
    assert cut["deletions"] == 2 and cut["deletion_rate"] == 0.5


def test_loops_and_script_share():
    looped = " ".join(["ერთი ორი სამი ოთხი ხუთი"] * 3)
    assert score.repeated_ngrams(looped.split()) > 0
    assert score.script_share("აბგ abc", "ka") == 0.5
    assert score.script_share("text", None) is None


def test_time_range_on_both_sides(tmp_path):
    ref = tmp_path / "ref.txt"
    ref.write_text(
        "[00:00:00 - 00:00:05] ერთი\n[00:14:10 - 00:14:20] ორი\n", encoding="utf-8"
    )
    lines = score.read_lines(ref)
    assert score.select(lines, 0, score.parse_time("13:57")) == "ერთი"
    assert score.parse_time("0:13:57") == 837


def test_reads_the_pipeline_docx_and_arrow_lines(tmp_path):
    doc = Document()
    doc.add_paragraph("Interview transcript")
    doc.add_paragraph("SPEAKER_00")
    doc.add_paragraph("[00:00:01 - 00:00:05] ერთი ორი")
    path = tmp_path / "a.docx"
    doc.save(str(path))
    assert score.read_lines(path) == [(1, "ერთი ორი")]
    arrow = tmp_path / "b.txt"
    arrow.write_text("[00:00:01 -> 00:00:05] სამი\n", encoding="utf-8")
    assert score.read_lines(arrow) == [(1, "სამი")]


def test_range_needs_timestamps(tmp_path):
    with pytest.raises(ValueError):
        score.select([(None, "x")], 0, 10)


def test_cli_writes_numbers_only(tmp_path, capsys):
    ref, hyp, out = tmp_path / "r.txt", tmp_path / "h.txt", tmp_path / "s.csv"
    ref.write_text(KA_REF + "\n", encoding="utf-8")
    hyp.write_text("[00:00:01 - 00:00:05] გამარჯობათ მადლობა\n", encoding="utf-8")
    code = score.main(
        ["--ref", str(ref), "--hyp", str(hyp), "--lang", "ka", "--csv", str(out)]
    )
    assert code == 0
    written = out.read_text(encoding="utf-8")
    assert "h.txt" in written and "გ" not in written  # no Georgian text


@pytest.mark.parametrize(
    "line,start,text",
    [
        ("[00:01:02 - 00:01:05] ერთი", 62, "ერთი"),
        ("[00:01:02 -> 00:01:05] ერთი", 62, "ერთი"),
        ("00:01:02 \u2013 00:01:05 ერთი", 62, "ერთი"),
        ("(00:01:02) ერთი", 62, "ერთი"),
        ("[0:01:02.500 - 0:01:05.000] ერთი", 62, "ერთი"),
        ("დედა: [00:01:02 - 00:01:05] ერთი", 62, "ერთი"),
        ("00:01:02: ერთი", 62, "ერთი"),
    ],
)
def test_timestamp_variants(tmp_path, line, start, text):
    path = tmp_path / "t.txt"
    path.write_text(line + "\n", encoding="utf-8")
    assert score.read_lines(path) == [(start, text)]


def test_srt_from_whisperx(tmp_path):
    path = tmp_path / "w.srt"
    path.write_text(
        "1\n00:00:01,000 --> 00:00:04,000\nერთი\nორი\n\n2\n00:14:10,000 --> 00:14:12,000\nსამი\n",
        encoding="utf-8",
    )
    lines = score.read_lines(path)
    assert lines == [(1, "ერთი ორი"), (850, "სამი")]
    assert score.select(lines, 0, 837) == "ერთი ორი"


def test_transcript_in_a_table(tmp_path):
    doc = Document()
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "[00:00:03 - 00:00:05]"
    table.cell(0, 1).text = "ერთი"
    path = tmp_path / "t.docx"
    doc.save(str(path))
    assert score.read_lines(path) == [(3, "ერთი")]


def test_reference_without_timestamps_is_used_whole(tmp_path, capsys):
    ref, hyp = tmp_path / "r.txt", tmp_path / "h.txt"
    ref.write_text("ერთი ორი\n", encoding="utf-8")
    hyp.write_text(
        "[00:00:01 - 00:00:05] ერთი ორი\n[00:15:00 - 00:15:05] სამი\n", encoding="utf-8"
    )
    code = score.main(
        ["--ref", str(ref), "--hyp", str(hyp), "--lang", "ka", "--to", "13:57"]
    )
    out = capsys.readouterr()
    assert code == 0
    assert "Reference has no timestamps" in out.err
    assert "0.0%" in out.out  # the line after 13:57 was left out


def test_untimed_hypothesis_with_a_range_says_why(tmp_path, capsys):
    ref, hyp = tmp_path / "r.txt", tmp_path / "h.txt"
    ref.write_text("[00:00:01 - 00:00:05] ერთი\n", encoding="utf-8")
    hyp.write_text("ერთი\n", encoding="utf-8")
    assert score.main(["--ref", str(ref), "--hyp", str(hyp), "--to", "1:00"]) == 1
    assert "use the AI_Backup .docx or .srt" in capsys.readouterr().err


def test_speaker_label_in_a_table_row(tmp_path):
    doc = Document()
    table = doc.add_table(rows=1, cols=3)
    table.cell(0, 0).text = "SPEAKER_00"
    table.cell(0, 1).text = "[00:00:07 - 00:00:09]"
    table.cell(0, 2).text = "ერთი"
    path = tmp_path / "t.docx"
    doc.save(str(path))
    assert score.read_lines(path) == [(7, "ერთი")]


def test_time_on_its_own_line_takes_the_text_below(tmp_path):
    doc = Document()
    for line in [
        "Interview transcript",
        "[00:00:01 - 00:00:05]",
        "ერთი",
        "ორი",
        "[00:00:06 - 00:00:09]",
        "სამი",
    ]:
        doc.add_paragraph(line)
    path = tmp_path / "t.docx"
    doc.save(str(path))
    assert score.read_lines(path) == [(1, "ერთი ორი"), (6, "სამი")]


def test_layout_hides_every_word():
    shape = score.layout_of("[00:01:02 - 00:01:05] დედა: გამარჯობა abc")
    assert shape == "[99:99:99 - 99:99:99] aaaa: aaaaaaaaa aaa"


def test_word_arrow_and_soft_line_breaks(tmp_path):
    """A corrected file: Word turned "->" into an arrow, and reviewers used
    Shift+Enter, so times and speaker labels sit inside one paragraph."""
    doc = Document()
    doc.add_paragraph("SPEAKER_00\n[00:00:02 \u2192 00:00:09] ერთი\nორი")
    doc.add_paragraph("\nSPEAKER_01\n[00:00:45 \u2192 00:00:50] სამი")
    path = tmp_path / "c.docx"
    doc.save(str(path))
    assert score.read_lines(path) == [
        (2, "ერთი ორი"),
        (45, "სამი"),
    ]


def test_pipeline_header_is_not_transcript(tmp_path):
    """The pipeline's own DOCX: 'Duration: 00:21:26' and the notes after it
    must not become a transcript line."""
    import json

    from audio_to_insight import docx_export

    data = {
        "language": "ka",
        "segments": [{"start": 1, "end": 4, "text": "ერთი", "speaker": "SPEAKER_00"}],
    }
    src = tmp_path / "x.json"
    src.write_text(json.dumps(data), encoding="utf-8")
    out = docx_export.write(
        src, tmp_path / "x.docx", provenance={"audio_seconds": 1286}
    )
    lines = score.read_lines(out)
    assert lines == [(1, "ერთი")]

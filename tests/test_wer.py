"""make wer: machine transcript vs the reviewer's _CORRECTED version."""

import csv
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("jiwer")

from docx import Document

from audio_to_insight import docx_export, nextcloud, pipeline, wer
from audio_to_insight.config import Project

SEGMENTS = {
    "language": "en",
    "segments": [
        {"speaker": "SPEAKER_00", "start": 0, "end": 2, "text": "How are you today?"},
        {
            "speaker": "SPEAKER_01",
            "start": 2,
            "end": 5,
            "text": "I am fine, Maria said.",
        },
    ],
}


def _machine_docx(tmp_path, data=SEGMENTS) -> Path:
    j = tmp_path / "rec.json"
    j.write_text(json.dumps(data), encoding="utf-8")
    return docx_export.write(j, tmp_path / "rec_transcript.docx")


def _corrected(machine: Path, out: Path, replace: dict[str, str]) -> Path:
    """A reviewer's edit: text changed in place, labels renamed."""
    doc = Document(str(machine))
    for p in doc.paragraphs:
        for run in p.runs:
            for old, new in replace.items():
                run.text = run.text.replace(old, new)
    doc.save(str(out))
    return out


class TestText:
    def test_only_transcript_lines_count(self, tmp_path):
        text, timestamps = wer.transcript_text(_machine_docx(tmp_path))
        assert timestamps
        assert text == "How are you today?\nI am fine, Maria said."
        assert "Interview transcript" not in text and "SPEAKER" not in text

    def test_normalize_any_script(self):
        assert wer.normalize("I am FINE, Maria said!") == "i am fine maria said"
        assert wer.normalize("Wie geht's? Gut.") == "wie geht s gut"
        arabic = "مرحبا، كيف"
        assert wer.normalize(arabic) == "مرحبا كيف"


class TestCompare:
    def test_identical_is_zero(self):
        assert wer.compare("a b c", "a b c")["wer"] == 0

    def test_counts(self):
        s = wer.compare("the cat sat on the mat", "the cat sit on mat")
        assert s["substitutions"] == 1 and s["deletions"] == 1
        assert s["wer"] == pytest.approx(2 / 6, abs=1e-4)

    def test_punctuation_and_case_do_not_count(self):
        assert wer.compare("I am fine, Maria said.", "i am fine maria said")["wer"] == 0

    def test_empty_reference_is_refused(self):
        with pytest.raises(ValueError):
            wer.compare("  ", "words")


class TestPairs:
    def test_corrected_vs_the_untouched_ai_backup_copy(self):
        """The reference is the reviewer's file; the hypothesis always comes
        from AI_Backup, never from the uncorrected copy in Working_On."""
        found = wer.pairs(
            [
                {"Path": "ID1/R/R_transcript.docx"},
                {"Path": "ID1/R/R_transcript CORRECTED.docx"},
                {"Path": "ID1/R/~$R_transcript CORRECTED.docx"},
            ],
            [{"Path": "ID1/R/R_transcript.docx"}],
        )
        assert [(p["corrected"], p["machine"]) for p in found] == [
            ("ID1/R/R_transcript CORRECTED.docx", "ID1/R/R_transcript.docx")
        ]

    def test_matches_by_recording_folder(self):
        found = wer.pairs(
            [
                {"Path": "ID1/REC001/REC001_transcript_CORRECTED.docx"},
                {"Path": "ID1/REC001/REC001.m4a"},
                {"Path": "ID2/REC002/REC002_transcript.docx"},  # not reviewed yet
                {"Path": "_unsorted/EN2/EN2_transcript_corrected.DOCX"},
            ],
            [
                {"Path": "ID1/REC001/REC001_transcript.docx"},
                {"Path": "ID1/REC001/REC001.json"},
                {"Path": "_unsorted/EN2/EN2_transcript.docx"},
            ],
        )
        assert [(p["folder"], p["machine"]) for p in found] == [
            ("ID1/REC001", "ID1/REC001/REC001_transcript.docx"),
            ("_unsorted/EN2", "_unsorted/EN2/EN2_transcript.docx"),
        ]

    def test_predecessor_naming_and_missing_machine(self):
        found = wer.pairs(
            [
                {"Path": "ID3/R1/R1_CORRECTED.docx"},
                {"Path": "ID4/R2/R2_CORRECTED.docx"},
            ],
            [{"Path": "ID3/R1/R1.docx"}],
        )
        assert found[0]["machine"] == "ID3/R1/R1.docx"
        assert found[1]["machine"] is None


def test_run_end_to_end_read_only(tmp_path, monkeypatch, caplog):
    machine = _machine_docx(tmp_path)
    corrected = _corrected(
        machine, tmp_path / "corrected.docx", {"Maria": "P07", "today": "today"}
    )
    files = {
        "nc:P/Transcriptions/Working_On/ID1/rec/rec_transcript_CORRECTED.docx": corrected,
        "nc:P/Transcriptions/AI_Backup/ID1/rec/rec_transcript.docx": machine,
    }
    monkeypatch.setattr(nextcloud, "use_password_from_env", lambda r: None)
    monkeypatch.setattr(nextcloud, "check_connection", lambda r: None)
    monkeypatch.setattr(
        pipeline, "discover_projects", lambda c: [Project(remote="nc", name="P")]
    )

    def list_recordings(folder):
        return [
            {"Path": path[len(folder) + 1 :]}
            for path in files
            if path.startswith(folder)
        ]

    def download(remote, local_dir, size=None):
        local_dir.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(files[remote], local_dir / Path(remote).name))

    writes = []
    monkeypatch.setattr(nextcloud, "list_files", lambda d: {})
    monkeypatch.setattr(nextcloud, "list_recordings", list_recordings)
    monkeypatch.setattr(nextcloud, "download", download)
    monkeypatch.setattr(nextcloud, "_run", lambda *a, **k: writes.append(a))

    class Cfg:
        state_dir = tmp_path / "state"
        nextcloud = type("NC", (), {"remote": "nc"})

    caplog.set_level("INFO")
    assert wer.run(Cfg) == 0
    assert writes == []  # nothing written to Nextcloud
    (row,) = csv.DictReader((tmp_path / "state" / "wer.csv").open())
    assert row["participant"] == "ID1" and row["recording"] == "rec"
    assert row["timestamps"] == "yes"
    assert row["reviewer_copy"] == "unknown"  # no marker records it
    assert row["substitutions"] == "1"  # Maria -> P07, a de-identification edit
    assert float(row["wer"]) == pytest.approx(1 / 9, abs=1e-3)
    assert "Maria" not in (tmp_path / "state" / "wer.csv").read_text()


def test_reads_a_reviewers_layout(tmp_path):
    """Word's arrow between the times and line breaks inside a paragraph, as
    in a real corrected file; the speaker label is not text."""
    from docx import Document

    doc = Document()
    doc.add_paragraph("Interview transcript")
    doc.add_paragraph("SPEAKER_00\n[00:00:02 -> 00:00:09] one two\nthree")
    path = tmp_path / "c.docx"
    doc.save(str(path))
    assert wer.transcript_text(path) == ("one two three", True)


class TestReviewerCopy:
    """Which machine DOCX the reviewer was given, as the marker records it."""

    BACKUP = (
        {"Path": "ID1/R/R_transcript.docx"},  # before engine families
        {"Path": "ID1/R/R_transcript.w.docx"},  # transcribed again later
        {"Path": "ID1/R/R_transcript.om.docx"},
    )
    WORKING = ({"Path": "ID1/R/R_transcript_CORRECTED.docx"},)

    def test_one_row_per_engine_never_two(self):
        found = wer.pairs(self.WORKING, self.BACKUP)
        assert [(p["machine"], p["engine"], p["reviewer_copy"]) for p in found] == [
            ("ID1/R/R_transcript.om.docx", "om", "unknown"),
            ("ID1/R/R_transcript.w.docx", "w", "unknown"),
        ]

    def test_the_reviewers_copy_is_used_and_marked(self):
        found = wer.pairs(
            self.WORKING, self.BACKUP, {"ID1/R": "ID1/R/R_transcript.docx"}
        )
        assert [(p["machine"], p["reviewer_copy"]) for p in found] == [
            ("ID1/R/R_transcript.docx", "yes"),
            ("ID1/R/R_transcript.om.docx", "no"),
        ]

    def test_read_from_the_marker_only_if_the_hash_matches(self, monkeypatch):
        listing = {
            ".complete.w.json": {},
            "R_transcript.w.docx": {"Hashes": {"sha1": "aa"}},
        }
        marker = json.dumps(
            {
                "completed_at": "2026-10-16T10:00:00+00:00",
                "working_on_docx": {"name": "R_transcript.w.docx", "sha1": "aa"},
            }
        )
        monkeypatch.setattr(nextcloud, "list_files", lambda d: listing)
        monkeypatch.setattr(nextcloud, "read_text", lambda p: marker)
        assert wer.reviewer_copies("nc:P/B", {"ID1/R"}) == {
            "ID1/R": "ID1/R/R_transcript.w.docx"
        }
        # Replaced since (transcribed again): the hash no longer matches.
        listing["R_transcript.w.docx"] = {"Hashes": {"sha1": "bb"}}
        assert wer.reviewer_copies("nc:P/B", {"ID1/R"}) == {}

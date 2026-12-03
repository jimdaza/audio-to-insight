"""Processing/RUN_REPORT.txt and the read-only translation check."""

from datetime import datetime, timezone

from audio_to_insight import layout, nextcloud, pipeline, presence, report, state
from audio_to_insight.config import Config, Project

WHEN = datetime(2026, 10, 9, 3, 0, tzinfo=timezone.utc)


def _build(**overrides):
    args = {
        "when": WHEN,
        "host": "vm",
        "code": "abc1234",
        "total": 4,
        "done_now": ["ID1/REC001.m4a"],
        "not_done": [
            ("ID2/REC002.m4a", pipeline.NEEDS_ATTENTION),
            ("EN2.ogg", pipeline.WAITING_UPLOAD),
        ],
        "issues": [("ID3/notes.pdf", state.ISSUE_NOT_AUDIO)],
        "translation": (["ID1/REC001/REC001_transcript_CORRECTED.docx"], ["x.docx"]),
        "needs_attention": pipeline.NEEDS_ATTENTION,
    }
    args.update(overrides)
    return report.build("Pilot Test", **args)


class TestBuild:
    def test_contents(self):
        text = _build()
        assert "4 recording(s): 1 transcribed in the last run, 1 done earlier" in text
        assert "1 NEED ATTENTION" in text
        assert (
            "Recordings/ID2/REC002.m4a  ->  Processing/ID2/REC002.m4a.failed.json"
            in text
        )
        assert "Recordings/EN2.ogg: " + pipeline.WAITING_UPLOAD in text
        assert "Recordings/ID3/notes.pdf: not an accepted audio format" in text
        assert "Working_On/ID1/REC001/REC001_transcript_CORRECTED.docx" in text
        assert "Translated/x.docx" in text

    def test_cut_off_transcripts_are_listed(self):
        text = _build(
            cut_off=[("ka/ID12.m4a", "37 of 92 segments cut off (chunk 30 s)")]
        )
        assert "TEXT MISSING" in text
        assert "Recordings/ka/ID12.m4a: 37 of 92 segments cut off" in text
        assert "TEXT MISSING" not in _build()

    def test_no_translation_section_without_translated_folder(self):
        text = _build(translation=None)
        assert "Translated" not in text

    def test_only_the_timestamp_changing_is_not_a_change(self):
        first = _build()
        later = _build(when=datetime(2026, 10, 10, 3, 0, tzinfo=timezone.utc))
        assert not report.changed(later, first)
        assert report.changed(_build(done_now=[]), first)
        assert report.changed(first, None)


class TestTranslationCheck:
    def test_rule(self):
        missing, misnamed = report.translation_check(
            [
                "ID1/REC001/REC001_transcript_CORRECTED.docx",  # translated
                "ID1/REC002/REC002_transcript_CORRECTED.docx",  # not yet
                "ID1/REC003/REC003_transcript.docx",  # not reviewed: ignored
                "ID1/REC004/~$C004_transcript_CORRECTED.docx",  # Word lock file
            ],
            [
                "REC001_transcript_translated.DOCX",
                "README.txt",
                "ID1/REC005_transcript_TRANSLATED.docx",  # not flat
                "REC006 english.docx",  # wrong name
            ],
        )
        assert missing == ["ID1/REC002/REC002_transcript_CORRECTED.docx"]
        assert misnamed == [
            "ID1/REC005_transcript_TRANSLATED.docx",
            "REC006 english.docx",
        ]


class TestWriting:
    def _project_run(self, monkeypatch, notes, dry_run=False):
        writes = []
        monkeypatch.setattr(nextcloud, "_READ_ONLY", set())
        monkeypatch.setattr(
            nextcloud, "list_dirs", lambda root, depth=2: set(layout.all_dirs())
        )
        monkeypatch.setattr(nextcloud, "dir_readable", lambda path: True)
        monkeypatch.setattr(
            nextcloud,
            "list_recordings",
            lambda p: (
                [{"Path": "ID1/REC001.m4a", "Name": "REC001.m4a", "Size": 5}]
                if p.endswith("Recordings")
                else []
            ),
        )
        monkeypatch.setattr(nextcloud, "read_text", lambda p: notes.get(p))

        def write_text(p, text, timeout=60):
            writes.append(p)
            notes[p] = text

        monkeypatch.setattr(nextcloud, "write_text", write_text)
        monkeypatch.setattr(
            pipeline,
            "process_one",
            lambda c, p, r, dry_run=False: pipeline.ALREADY_DONE,
        )
        config = Config.__new__(Config)
        config.audio_formats = ["m4a"]
        pipeline.run_project(config, Project(remote="nc", name="P"), dry_run=dry_run)
        return writes

    def test_written_once_then_only_when_changed(self, monkeypatch):
        notes = {}
        target = "nc:P/Processing/RUN_REPORT.txt"
        machine = f"nc:P/Processing/_machines/{presence.host()}.txt"
        # This machine's note too, once a day (presence.py).
        assert self._project_run(monkeypatch, notes) == [target, machine]
        assert self._project_run(monkeypatch, notes) == []  # nothing new

    def test_dry_run_writes_nothing(self, monkeypatch):
        assert self._project_run(monkeypatch, {}, dry_run=True) == []


def test_translation_check_reads_the_standard_folder(monkeypatch):
    monkeypatch.setattr(nextcloud, "list_recordings", lambda p: [])
    monkeypatch.setattr(nextcloud, "dir_readable", lambda p: True)
    assert pipeline._translation_findings(Project(remote="nc", name="New")) == (
        [],
        [],
        [],
    )


def test_missing_translated_folder_is_no_warning(monkeypatch, caplog):
    """Dry run before the first real run: Translated/ does not exist yet."""
    monkeypatch.setattr(nextcloud, "dir_readable", lambda p: False)
    monkeypatch.setattr(
        nextcloud,
        "list_recordings",
        lambda p: (_ for _ in ()).throw(AssertionError("must not list")),
    )
    assert pipeline._translation_findings(Project(remote="nc", name="New")) is None
    assert "skipped" not in caplog.text


def test_two_participants_same_recording_name_are_reported():
    working = [
        "ID1/REC001/REC001_transcript_CORRECTED.docx",
        "ID2/REC001/REC001_transcript_CORRECTED.docx",
        "ID3/REC009/REC009_transcript_CORRECTED.docx",
    ]
    clashes = report.translation_clashes(working)
    assert clashes == working[:2]
    # One translation exists: which one it belongs to cannot be told, so
    # neither is counted as translated or as missing; they are reported.
    missing, _ = report.translation_check(
        working, ["REC001_transcript_TRANSLATED.docx"]
    )
    assert missing == ["ID3/REC009/REC009_transcript_CORRECTED.docx"]
    text = _build(translation=(missing, []), clashes=clashes)
    assert "SAME TRANSLATION NAME" in text
    assert "Working_On/ID2/REC001/REC001_transcript_CORRECTED.docx" in text

"""Translation in the run (translate_step; docs/design/TRANSLATION.md, step
2): on a real folder with the real rclone, a stand-in for DKFZ's API.

Pins: only `_CORRECTED` files in Working_On are read; the translation goes
flat into Translated/ by the report's name rule and is never written over;
Working_On and Recordings are never written; English is skipped and not
sent again; a failure leaves a note and the run goes on; three failures
wait for a person; a used-up limit stops the rest of the run; no key means
"not configured", never an error; the run report says what happened."""

from __future__ import annotations

import json

import pytest
from test_local_folder import RCLONE, run_once, tree
from test_translate import ARABIC, ENGLISH, Fake, _english, _transcript

from audio_to_insight import nextcloud, pipeline, translate, translate_step
from audio_to_insight.config import Config

pytestmark = pytest.mark.skipif(not RCLONE, reason="rclone is not installed")
# Its fixture `mac`: a projects folder on the Mac, rclone pointed at it.
pytest_plugins = ["test_local_folder"]


@pytest.fixture
def api(monkeypatch):
    """DKFZ's API, stood in for: Arabic in, English out, every call seen."""
    fake = Fake(_english)
    monkeypatch.setenv("DKFZ_API_KEY", "key-from-itcf")
    monkeypatch.setattr(nextcloud, "LOCK_SETTLE_SECONDS", 0)
    monkeypatch.setattr(translate_step, "_backend", lambda config: fake)
    return fake


def _reviewed(study, tmp_path, name="REC001_transcript_CORRECTED.docx", **kw):
    """A reviewer's corrected transcript in Working_On/ID1/REC001/."""
    made = _transcript(tmp_path, ARABIC, **kw)
    folder = study / "Transcriptions" / "Working_On" / "ID1" / "REC001"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    made.rename(target)
    return target


def _translated(study):
    return sorted(
        p.name for p in (study / "Transcriptions" / "Translated").glob("*.docx")
    )


def test_a_run_translates_the_reviewed_transcript(mac, api, tmp_path):
    run_once()  # the recording first: its folders and its transcript
    corrected = _reviewed(mac, tmp_path)
    before = tree(mac / "Transcriptions" / "Working_On") | tree(mac / "Recordings")
    run_once()
    assert _translated(mac) == ["REC001_transcript_TRANSLATED.docx"]
    lines = translate.read_source(
        mac / "Transcriptions" / "Translated" / "REC001_transcript_TRANSLATED.docx"
    ).units
    assert any(u.text == ENGLISH["عندي 3 أطفال"] for u in lines)
    # Read only: Working_On and Recordings exactly as they were.
    assert (
        tree(mac / "Transcriptions" / "Working_On") | tree(mac / "Recordings") == before
    )
    assert corrected.exists()
    # No note left behind, the report says so, a row for the thesis.
    assert not list((mac / "Processing").rglob("*.lock"))
    text = (mac / "Processing" / "RUN_REPORT.txt").read_text()
    assert (
        "Translated in the last run" in text and "Corrected, not translated" not in text
    )
    rows = Config.load().state_dir / translate.LOG_NAME
    assert json.loads(rows.read_text().splitlines()[-1])["outcome"] == "translated"


def test_a_translation_is_never_made_twice_or_overwritten(mac, api, tmp_path):
    run_once()
    _reviewed(mac, tmp_path)
    run_once()
    target = mac / "Transcriptions" / "Translated" / "REC001_transcript_TRANSLATED.docx"
    target.write_bytes(b"the team's own edit")
    calls = len(api.calls)
    run_once()
    assert len(api.calls) == calls  # nothing sent again
    assert target.read_bytes() == b"the team's own edit"


def test_a_reviewers_spelling_gets_the_reports_name(mac, api, tmp_path):
    run_once()
    _reviewed(mac, tmp_path, name="REC001_transcript corrected.docx")
    run_once()
    assert _translated(mac) == ["REC001_transcript_TRANSLATED.docx"]


def test_only_reviewed_files_are_read(mac, api, tmp_path):
    run_once()  # Working_On holds the machine's REC001_transcript.docx
    run_once()
    assert not api.calls and _translated(mac) == []


def test_english_is_skipped_and_not_sent_again(mac, api, tmp_path):
    run_once()
    _reviewed(mac, tmp_path, language="en")
    run_once()
    run_once()
    assert not api.calls and _translated(mac) == []
    assert (
        "In English, so not translated"
        in (mac / "Processing" / "RUN_REPORT.txt").read_text()
    )


def test_without_a_key_it_is_not_configured(mac, api, tmp_path, monkeypatch):
    monkeypatch.delenv("DKFZ_API_KEY")
    run_once()
    _reviewed(mac, tmp_path)
    run_once()  # the run itself is fine
    assert not api.calls
    text = (mac / "Processing" / "RUN_REPORT.txt").read_text()
    assert "translation not configured" in text


def test_switched_off_in_config(mac, api, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("nextcloud: {remote: nc}\ntranslation: {enabled: false}\n")
    monkeypatch.setenv("AUDIO_TO_INSIGHT_CONFIG", str(cfg))
    run_once()
    _reviewed(mac, tmp_path)
    run_once()
    assert not api.calls


def test_a_failure_leaves_a_note_then_waits_for_a_person(mac, api, tmp_path):
    def broken(language, context, lines):
        raise translate.TranslationError("DKFZ API: no usable answer")

    api.translate = broken
    run_once()
    _reviewed(mac, tmp_path)
    for _ in range(3):
        run_once()  # never fails the run
    note = (
        mac
        / "Processing"
        / "_translation"
        / "REC001_transcript_TRANSLATED.docx.failed.json"
    )
    assert json.loads(note.read_text())["attempts"] == 3
    run_once()  # a fourth run does not try again
    assert json.loads(note.read_text())["attempts"] == 3
    text = (mac / "Processing" / "RUN_REPORT.txt").read_text()
    assert "TRANSLATION NEEDS ATTENTION" in text
    assert _translated(mac) == []


def test_a_used_up_limit_stops_the_rest_of_the_run(mac, api, tmp_path):
    asked = []

    def limit(language, context, lines):
        asked.append(1)
        raise translate.QuotaReached("DKFZ API usage limit reached (resets at 6:00)")

    api.translate = limit
    run_once()
    _reviewed(mac, tmp_path)
    _reviewed(mac, tmp_path, name="REC001_b_CORRECTED.docx")
    run_once()
    assert len(asked) == 1  # the second file was not even tried
    assert not list((mac / "Processing").rglob("*.failed.json"))  # not the files' fault
    assert "usage limit" in (mac / "Processing" / "RUN_REPORT.txt").read_text()


def test_translate_only_transcribes_nothing(mac, api, tmp_path, monkeypatch):
    run_once()
    _reviewed(mac, tmp_path)
    monkeypatch.setattr(
        pipeline, "process_one", lambda *a, **k: pytest.fail("transcribed")
    )
    assert pipeline.run_once(Config.load(), translate_only=True) == 0
    assert _translated(mac) == ["REC001_transcript_TRANSLATED.docx"]


def test_a_dry_run_only_says_what_it_would_do(mac, api, tmp_path, caplog):
    run_once()
    _reviewed(mac, tmp_path)
    with caplog.at_level("INFO"):
        assert pipeline.run_once(Config.load(), dry_run=True) == 0
    assert (
        "would translate Working_On/ID1/REC001/REC001_transcript_CORRECTED.docx"
        in caplog.text
    )
    assert not api.calls and _translated(mac) == []


def test_another_machines_lock_is_respected(mac, api, tmp_path):
    from datetime import datetime, timezone

    from audio_to_insight import state

    run_once()
    _reviewed(mac, tmp_path)
    lock = (
        mac / "Processing" / "_translation" / "REC001_transcript_TRANSLATED.docx.lock"
    )
    lock.parent.mkdir(parents=True)
    lock.write_text(state.lock_note("the-vm", "theirs", datetime.now(timezone.utc)))
    run_once()
    assert not api.calls and lock.exists()


def test_nothing_of_the_text_reaches_the_log(mac, api, tmp_path, caplog):
    run_once()
    _reviewed(mac, tmp_path)
    with caplog.at_level("DEBUG"):
        run_once()
    for source, english in ENGLISH.items():
        if english != "[laughs]":
            assert source not in caplog.text and english not in caplog.text


def test_a_killed_runs_translation_files_are_swept(tmp_path):
    """Interview text never stays on the machine: a run killed while
    translating leaves staging/_translation/translate-*/, which the next
    run's housekeeping removes after 24 hours, as for a recording."""
    import os
    import time

    from audio_to_insight import housekeeping

    left = tmp_path / translate_step.FOLDER / "translate-abc" / "in"
    left.mkdir(parents=True)
    (left / "REC001_transcript_CORRECTED.docx").write_bytes(b"text")
    old = time.time() - 25 * 3600
    for path in (left / "REC001_transcript_CORRECTED.docx", left):
        os.utime(path, (old, old))
    housekeeping.clean_staging(tmp_path)
    assert not (left / "REC001_transcript_CORRECTED.docx").exists()


def test_an_unreachable_api_skips_the_run_and_blames_no_file(mac, api, tmp_path):
    """The Mac outside DKFZ's network, hourly: before, every reviewed file
    got a failure note per run and "needed attention" after three hours."""

    def away():
        raise translate.TranslationError(
            "DKFZ API: cannot reach https://llm-api.aic.dkfz.de/v1/models; it "
            "answers only inside DKFZ's network (or its VPN)"
        )

    api.check_model = away
    run_once()
    _reviewed(mac, tmp_path)
    _reviewed(mac, tmp_path, name="REC001_b_CORRECTED.docx")
    for _ in range(4):
        run_once()
    assert not list((mac / "Processing").rglob("*.failed.json"))
    assert not api.calls
    text = (mac / "Processing" / "RUN_REPORT.txt").read_text()
    assert "translation skipped this run" in text
    assert "NEEDS ATTENTION" not in text


def test_the_name_rule_is_one_for_every_module(tmp_path):
    """make translate-folder once skipped "... corrected.docx" that the run
    translated, and named it differently."""
    from analysis import coding_eval
    from audio_to_insight import report, wer

    for name in (
        "REC001_transcript_CORRECTED.docx",
        "REC001_transcript-corrected.docx",
        "REC001_transcript corrected.docx",
    ):
        assert translate.translated_name(tmp_path / name) == (
            "REC001_transcript_TRANSLATED.docx"
        )
        assert translate_step.translated_name(f"ID1/{name}") == (
            "REC001_transcript_TRANSLATED.docx"
        )
    assert translate.report.CORRECTED is report.CORRECTED
    assert wer.CORRECTED is report.CORRECTED is coding_eval.CORRECTED


def _report(study) -> str:
    return (study / "Processing" / "RUN_REPORT.txt").read_text()


def test_a_reviewed_file_with_no_change_is_translated_with_a_note(mac, api, tmp_path):
    """Owner, 2026-11-01: a reviewer may leave a good transcript as it is,
    so never a stop; but not one changed word may also mean nobody
    replaced the names, so the report asks for a check."""
    import shutil

    run_once()  # the machine transcript in AI_Backup, its copy in Working_On
    backup = mac / "Transcriptions" / "AI_Backup" / "ID1" / "REC001"
    machine = next(backup.glob("REC001_transcript*.docx"))
    working = mac / "Transcriptions" / "Working_On" / "ID1" / "REC001"
    shutil.copyfile(machine, working / "REC001_transcript_CORRECTED.docx")
    run_once()
    assert _translated(mac) == ["REC001_transcript_TRANSLATED.docx"]  # no stop
    text = _report(mac)
    assert "not one word differs from the machine transcript" in text
    assert "Working_On/ID1/REC001/REC001_transcript_CORRECTED.docx" in text


def test_a_corrected_file_gets_no_note(mac, api, tmp_path):
    run_once()
    _reviewed(mac, tmp_path)  # a reviewer's own text
    run_once()
    assert _translated(mac) == ["REC001_transcript_TRANSLATED.docx"]
    assert "not one word differs" not in _report(mac)


def test_working_on_and_translated_are_listed_once_per_run(
    mac, api, tmp_path, monkeypatch
):
    """Owner, 2026-11-01: translation, coding and the report each listed
    both folders; now the run lists them once, and the translation made in
    the run is seen by the report all the same."""
    run_once()
    _reviewed(mac, tmp_path)
    listed = []
    real = nextcloud.list_recordings

    def counting(path):
        listed.append(path)
        return real(path)

    monkeypatch.setattr(nextcloud, "list_recordings", counting)
    run_once()
    assert _translated(mac) == ["REC001_transcript_TRANSLATED.docx"]
    working = [p for p in listed if p.endswith("Transcriptions/Working_On")]
    translated = [p for p in listed if p.endswith("Transcriptions/Translated")]
    assert (len(working), len(translated)) == (1, 1), listed
    report = (mac / "Processing" / "RUN_REPORT.txt").read_text()
    assert "Corrected, not translated yet" not in report  # it saw the upload

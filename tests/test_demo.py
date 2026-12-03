"""make demo (owner, 2026-10-31): the whole pipeline on the two public-domain
readings, with the real rclone, stand-ins for the speech engines and the
models (no network).

Pins: every stage is reached (transcription, the simulated review,
translation of the German reading, the AI coding of both, the .qdpx, the
run report); the demo's records stay in its own folder, never in the thesis
data's state/; nothing outside system/demo is written; a run going on this
machine stops it; a backend without what it needs is a MISS with the
reason, exit 3, never a traceback."""

from __future__ import annotations

from pathlib import Path

import demo_machine
import pytest
from test_coding_step import Model
from test_local_folder import RCLONE
from test_translate import Fake

from audio_to_insight import (
    coding_step,
    demo,
    llm,
    pipeline,
    transcribe,
    translate_step,
)

pytestmark = pytest.mark.skipif(not RCLONE, reason="rclone is not installed")


@pytest.fixture
def machine(tmp_path, monkeypatch):
    home = demo_machine.prepare(tmp_path, monkeypatch)
    monkeypatch.setenv("DKFZ_API_KEY", "key-from-itcf")
    monkeypatch.setattr(
        translate_step,
        "_backend",
        lambda config: Fake(lambda text: "I have three children at home now", "de"),
    )
    model = Model()
    monkeypatch.setattr(coding_step, "_client", lambda config: model)
    return home


def _files(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def test_every_stage_is_reached(machine, capsys):
    before = _files(machine) - {"state/run.lock"}
    assert demo.main([]) == 0
    out = capsys.readouterr().out
    assert "MISS" not in out and out.count("ok  ") == 7
    project = demo.folder() / "projects" / demo.PROJECT
    assert (
        project / "Transcriptions" / "Translated" / "de_transcript_TRANSLATED.docx"
    ).is_file()
    assert list((project / "Analysis" / "AI_Coding").glob("AI_coding_*.qdpx"))
    # Its records are its own; the thesis data's state/ got nothing.
    assert (demo.folder() / "work" / "state" / "bench.jsonl").is_file()
    assert (demo.folder() / "work" / "state" / "coding.jsonl").is_file()
    outside = {f for f in _files(machine) - before if not f.startswith("demo/")}
    assert outside <= {"state/run.lock"}


def test_a_second_demo_starts_afresh(machine):
    assert demo.main([]) == 0
    stale = demo.folder() / "leftover.txt"
    stale.write_text("from before")
    assert demo.main([]) == 0
    assert not stale.exists()


def test_a_missing_backend_is_a_miss_with_the_reason(machine, monkeypatch, capsys):
    def away(config):
        raise llm.Unreachable("Ollama is not running on this Mac")

    monkeypatch.setattr(coding_step, "_client", away)
    assert demo.main(["--backend", "ollama", "--model", "gemma4:e4b"]) == 3
    captured = capsys.readouterr()
    assert "MISS  AI-coded" in captured.out and "Ollama running" in captured.err
    assert "nothing leaves this Mac" in captured.out


def test_never_beside_a_real_run(machine, monkeypatch):
    monkeypatch.setattr(pipeline, "_hold_run_lock", lambda config: None)
    assert demo.main([]) == 1


def test_a_reading_the_first_run_did_not_finish_is_named(machine, monkeypatch, capsys):
    """Found on the Mac (2026-11-02): one reading not finished in the first
    run left the review, its translation and its coding missing, and the
    closing line blamed the backend. It names the reading and the log now,
    and the log is kept."""
    speech = transcribe.run
    tries = []

    def once_failing(audio, out, **kwargs):
        if audio.stem.startswith("en") and not tries:
            tries.append(audio.name)
            raise RuntimeError("stand-in failure")
        return speech(audio, out, **kwargs)

    monkeypatch.setattr(transcribe, "run", once_failing)
    assert demo.main([]) == 3
    captured = capsys.readouterr()
    assert len(tries) == 1  # the first run only
    assert "The first run did not finish Recordings/ID1/en.flac" in captured.out
    assert "MISS  review simulated" in captured.out
    assert (
        "Recordings/ID1/en.flac" in captured.err and "key in .env" not in captured.err
    )
    log = demo.folder() / "work" / "logs" / "pipeline.log"
    assert "stand-in failure" in log.read_text()
    assert str(log) in captured.out


def test_a_transcription_only_project(machine, monkeypatch, capsys):
    """A project whose marker says translate_and_code: false (owner,
    2026-11-28): transcribed and reviewed as always, but nothing is sent to
    a model, nothing lands in Translated/ or Analysis/AI_Coding/, and the
    run report says why, with no "not translated yet" lines."""
    from audio_to_insight import layout

    sent = []
    monkeypatch.setattr(
        translate_step, "_backend", lambda config: sent.append("translation")
    )
    monkeypatch.setattr(coding_step, "_client", lambda config: sent.append("coding"))
    monkeypatch.setattr(
        layout, "MARKER_TEXT", layout.MARKER_TEXT + "translate_and_code: false\n"
    )
    assert demo.main([]) == 3  # translation and coding are MISS, by design
    out = capsys.readouterr().out
    assert sent == []
    assert "ok    transcribed (completion markers): 2 of 2" in out
    project = demo.folder() / "projects" / demo.PROJECT
    assert not list((project / "Transcriptions" / "Translated").glob("*.docx"))
    assert not list((project / "Analysis" / "AI_Coding").glob("*.qdpx"))
    report = (project / "Processing" / "RUN_REPORT.txt").read_text()
    assert "Transcription only:" in report
    assert "not translated yet" not in report
    # A step run alone respects it too (make translate, make code).
    config = demo.prepare("dkfz", None, None)
    pipeline.run_once(config)
    pipeline.run_once(config, translate_only=True)
    pipeline.run_once(config, code_only=True)
    assert sent == []

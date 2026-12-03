"""The speech test at install (owner's decision, 2026-10-28): English and
German through every step once, so their models are on the Mac before the
first interview. The recordings are the real ones (speech-test/); the
engines are stand-ins here."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from audio_to_insight import config, docx_export, language_id, transcribe, warmup
from audio_to_insight.config import Config

REPO = Path(__file__).resolve().parent.parent


def test_the_recordings_ship_with_the_code_and_match_their_checksums():
    for code in warmup.LANGUAGES:
        path = warmup.recording(code)
        assert path.stat().st_size > 100_000  # real audio, not a placeholder
    notice = (REPO / "speech-test" / "NOTICE.txt").read_text()
    assert "LibriVox" in notice and "Public" in notice  # the credit and licence


def test_a_damaged_recording_is_refused(tmp_path):
    folder = tmp_path / "speech-test"
    folder.mkdir()
    for name in ("PACK.json", "en.flac"):
        (folder / name).write_bytes((REPO / "speech-test" / name).read_bytes())
    (folder / "en.flac").write_bytes(b"not the recording")
    with pytest.raises(warmup.SpeechTestError, match="does not match"):
        warmup.recording("en", folder)
    with pytest.raises(warmup.SpeechTestError, match="missing"):
        warmup.recording("de", folder)


def test_only_these_two_recordings_may_enter_git():
    """Hard rule 5: the data hook allows the two by name, nothing else."""
    import subprocess

    hook = REPO / "scripts" / "check_no_data.py"
    ok = subprocess.run(
        ["python3", str(hook), "speech-test/en.flac", "speech-test/de.flac"],
        check=False,
    )
    assert ok.returncode == 0
    other = subprocess.run(
        ["python3", str(hook), "speech-test/interview.flac"],
        capture_output=True,
        check=False,
    )
    assert other.returncode == 1
    audio = sorted(p.name for p in (REPO / "speech-test").iterdir())
    assert audio == ["NOTICE.txt", "PACK.json", "de.flac", "en.flac"]
    # And every one of them in git (*.json is ignored elsewhere; PACK.json
    # once slipped out that way).
    tracked = subprocess.run(
        ["git", "ls-files", "speech-test"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    if tracked:  # a zip copy has no git
        assert sorted(Path(t).name for t in tracked) == audio


class _Result:
    def __init__(self, work: Path, engine: str):
        self.json_path = work / "x.json"
        self.json_path.write_text("{}")
        self.engine = engine
        self.engine_fallback = None
        self.aligned = True
        self.diarized = True
        self.fallback_reason = None
        self.n_segments = 3


class _Lid:
    def __init__(self, language):
        self.verdict = language
        self.language = language
        self.error = None


@pytest.fixture
def stand_ins(monkeypatch):
    """Language ID and engines replaced; records what ran."""
    calls = []
    monkeypatch.setattr(transcribe, "pcm_copy", lambda audio, work: None)

    def lid(audio, work, pcm=None):
        language = "de" if "-de" in audio.name else "en"
        calls.append(("language_id", language))
        return _Lid(language)

    monkeypatch.setattr(language_id, "run", lid)
    monkeypatch.setattr(language_id, "close", lambda: calls.append(("close",)))

    def run(audio, work, **kw):
        calls.append(("transcribe", kw["engine"], kw["compute_type"]))
        return _Result(work, kw["engine"])

    monkeypatch.setattr(transcribe, "run", run)
    monkeypatch.setattr(docx_export, "write", lambda *a, **k: None)
    return calls


def _config(monkeypatch) -> Config:
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    (config.home_dir() / "state").mkdir(parents=True, exist_ok=True)
    return Config.load(REPO / "config" / "config.example.yaml")


def test_english_and_german_go_through_every_step(stand_ins, monkeypatch):
    cfg = _config(monkeypatch)
    lines = []
    assert warmup.run(cfg, out=lines.append)
    assert [c for c in stand_ins if c[0] == "language_id"] == [
        ("language_id", "en"),
        ("language_id", "de"),
    ]
    ran = [c for c in stand_ins if c[0] == "transcribe"]
    tr = cfg.transcription
    # Each language on the routed engine (Whisper on the GPU); no separate
    # CPU pass: the CPU's copy is fetched only if a run falls back to it.
    assert ran == [
        ("transcribe", tr.whisper_engine, tr.compute_type),
        ("transcribe", tr.whisper_engine, tr.compute_type),
    ]
    assert stand_ins[-1] == ("close",)
    state = json.loads((config.home_dir() / "state" / warmup.STATE_NAME).read_text())
    assert state["passed"] and [x["language"] for x in state["languages"]] == [
        "en",
        "de",
    ]
    # Nothing left behind but the record: the temporary folder is gone.
    assert not list((config.home_dir() / "cache").glob("speech-test-*"))


def test_it_runs_once(stand_ins, monkeypatch):
    cfg = _config(monkeypatch)
    assert warmup.run(cfg, out=lambda _: None)
    stand_ins.clear()
    lines = []
    assert warmup.run(cfg, out=lines.append)
    assert not stand_ins  # skipped: nothing it depends on changed
    assert "passed on" in lines[0]
    assert warmup.run(cfg, force=True, out=lambda _: None)
    assert any(c[0] == "transcribe" for c in stand_ins)  # FORCE=1 runs it again


def test_a_changed_engine_runs_it_again(stand_ins, monkeypatch):
    cfg = _config(monkeypatch)
    assert warmup.run(cfg, out=lambda _: None)
    stand_ins.clear()
    monkeypatch.setattr(cfg.transcription, "model", "large-v3-turbo")
    assert warmup.run(cfg, out=lambda _: None)
    assert any(c[0] == "transcribe" for c in stand_ins)


def test_a_failed_download_fails_the_test_and_says_why(stand_ins, monkeypatch):
    cfg = _config(monkeypatch)

    def blocked(audio, work, **kw):
        raise transcribe.TranscriptionError(
            f"alignment model missing (downloading a model failed. "
            f"{transcribe.NETWORK_HINT})"
        )

    monkeypatch.setattr(transcribe, "run", blocked)
    lines = []
    assert not warmup.run(cfg, out=lines.append)
    assert any("FAIL" in line and "another network" in line for line in lines)
    state = json.loads((config.home_dir() / "state" / warmup.STATE_NAME).read_text())
    assert not state["passed"] and "another network" in state["error"]
    assert ("close",) in stand_ins
    # Not recorded as passed: the next install runs it again.
    monkeypatch.setattr(transcribe, "run", lambda audio, work, **kw: _Result(work, "x"))
    stand_ins.clear()
    assert warmup.run(cfg, out=lambda _: None)


def test_uncertain_language_or_fallback_is_only_a_note(stand_ins, monkeypatch):
    cfg = _config(monkeypatch)
    monkeypatch.setattr(language_id, "run", lambda audio, work, pcm=None: _Lid(None))
    lines = []
    assert warmup.run(cfg, out=lines.append)
    assert any(line.startswith("  note") for line in lines)


def test_no_benchmark_row_and_nothing_in_a_project(stand_ins, monkeypatch):
    cfg = _config(monkeypatch)
    assert warmup.run(cfg, out=lambda _: None)
    home = config.home_dir()
    assert not (home / "state" / "bench.jsonl").exists()
    assert not (home / "staging").exists() or not any((home / "staging").iterdir())


def test_the_installer_runs_it_after_the_environments():
    text = (REPO / "install.sh").read_text()
    main = text.split("main() {", 1)[1]
    assert (
        main.index("environment")
        < main.index("speech_test")
        < main.index("first_project")
    )
    assert "STEPS=7" in text
    native = (REPO / "scripts" / "native.sh").read_text()
    assert "|warmup|" in native and "a2i_python_command" in native  # shared


@pytest.mark.parametrize("missing", ["aligned", "diarized"])
def test_no_word_timing_or_speakers_fails_the_test(stand_ins, monkeypatch, missing):
    """2026-10-29, in the VM's image: behind a proxy NLTK refused to fetch
    alignment's sentence splitter, and every transcript would have lost its
    word timing while the test only noted it. Now it fails and says why."""
    cfg = _config(monkeypatch)

    def run(audio, work, **kw):
        result = _Result(work, kw["engine"])
        setattr(result, missing, False)
        result.fallback_reason = "word alignment skipped: LookupError: punkt_tab"
        return result

    monkeypatch.setattr(transcribe, "run", run)
    lines = []
    assert not warmup.run(cfg, out=lines.append)
    assert any("punkt_tab" in line for line in lines)
    state = json.loads((config.home_dir() / "state" / warmup.STATE_NAME).read_text())
    assert not state["passed"]

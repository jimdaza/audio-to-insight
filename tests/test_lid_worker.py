"""Language ID keeps its models loaded for the whole run (owner's decision,
2026-10-16): one lid_runner --serve worker judges every recording, so
VoxLingua107 and Whisper large-v3 are loaded once per run. These tests run
the real serve() protocol in a real process, with only the detectors faked.
"""

from __future__ import annotations

import io
import json
import sys

import pytest

from audio_to_insight import bench, language_id, lid_runner, pipeline

REPORT = {
    "verdict": "ka",
    "voxlingua107": {"language": "ka", "votes": "5/5", "share": 1.0},
    "whisper_large_v3": {"language": "ka", "votes": "4/5", "share": 0.8},
    "versions": {"python": "3.12.11"},
}

# A stand-in for venv-lid's python: the real lid_runner, its detectors
# replaced by what the 16 kHz file says ("ok", "fail", "crash", "hang").
FAKE = f"""#!{sys.executable}
import importlib.util, json, os, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("lid_runner", {str(lid_runner.__file__)!r})
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.read_wav = lambda p: p.read_text()
jobs = []
def detect(audio, windows, savedir):
    print("a library's notice on stdout")
    if audio == "crash":
        os._exit(5)
    if audio == "hang":
        time.sleep(30)
    if audio == "fail":
        raise ValueError("cannot judge")
    jobs.append(audio)
    return {{**{REPORT!r}, "models_reused": len(jobs) > 1, "pid": os.getpid()}}
m.detect = detect
sys.exit(m.serve(Path(".")))
"""


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO_TO_INSIGHT_LID_KEEP_LOADED", "1")
    python = language_id.lid_python()
    python.parent.mkdir(parents=True)
    python.write_text(FAKE)
    python.chmod(0o755)
    yield
    language_id.close()


def judge(tmp_path, what: str) -> language_id.LanguageId:
    pcm = tmp_path / f"{what}.audio16k.wav"
    pcm.write_text(what)
    return language_id.run(tmp_path / "REC001.m4a", tmp_path, pcm=pcm)


def _pid():
    return language_id._worker.proc.pid


def test_models_are_loaded_once_per_run(tmp_path, worker):
    first = judge(tmp_path, "ok")
    pid = _pid()
    second = judge(tmp_path, "ok")
    assert first.language == second.language == "ka"
    assert (first.models_reused, second.models_reused) == (False, True)
    assert _pid() == pid  # the same process judged both
    assert second.row()["models_reused"] is True
    language_id.close()
    assert language_id._worker is None


def test_a_failed_job_is_uncertain_and_the_worker_goes_on(tmp_path, worker):
    judge(tmp_path, "ok")
    pid = _pid()
    found = judge(tmp_path, "fail")
    assert found.uncertain and "cannot judge" in found.error
    # Stopped after a failure: the next recording gets a fresh worker.
    assert language_id._worker is None
    assert judge(tmp_path, "ok").language == "ka" and _pid() != pid


def test_a_dead_worker_is_uncertain_and_replaced(tmp_path, worker):
    found = judge(tmp_path, "crash")
    assert found.uncertain and found.error.startswith("exit 5")
    assert judge(tmp_path, "ok").models_reused is False  # loaded afresh


def test_a_hanging_worker_is_stopped(tmp_path, worker, monkeypatch):
    monkeypatch.setattr(language_id, "TIMEOUT_SECONDS", 1)
    judge(tmp_path, "ok")
    proc = language_id._worker.proc
    found = judge(tmp_path, "hang")
    assert found.uncertain and "timeout" in found.error
    assert proc.poll() is not None  # killed, not left holding its memory


def test_one_process_per_recording_on_a_smaller_mac(monkeypatch):
    monkeypatch.delenv("AUDIO_TO_INSIGHT_LID_KEEP_LOADED")
    monkeypatch.setattr(language_id, "memory_gb", lambda: 16.0)
    assert not language_id.keep_loaded()
    monkeypatch.setattr(language_id, "memory_gb", lambda: 24.0)
    assert language_id.keep_loaded()
    monkeypatch.setenv("AUDIO_TO_INSIGHT_LID_KEEP_LOADED", "0")
    assert not language_id.keep_loaded()


def test_serve_keeps_replies_apart_from_library_output(tmp_path, monkeypatch):
    monkeypatch.setattr(lid_runner, "read_wav", lambda p: "audio")

    def detect(audio, windows, savedir):
        print("noise")
        return {"verdict": "de"}

    monkeypatch.setattr(lid_runner, "detect", detect)
    out = tmp_path / "out.json"
    requests = io.StringIO(json.dumps({"wav": "x.wav", "out": str(out)}) + "\n")
    replies = io.StringIO()
    real = sys.stdout
    try:
        assert lid_runner.serve(tmp_path, requests, replies) == 0
    finally:
        sys.stdout = real
    assert replies.getvalue() == lid_runner.REPLY + '{"ok": true}\n'
    assert json.loads(out.read_text())["verdict"] == "de"


def test_reused_rows_are_not_pooled():
    row = {"runtime": "native-macos", "engine": "whispermlx"}
    fresh = {**row, "language_id": {"verdict": "de", "models_reused": False}}
    reused = {**row, "language_id": {"verdict": "de", "models_reused": True}}
    assert bench.setup(fresh) != bench.setup(reused)
    assert bench.setup(fresh) == bench.setup(
        {**row, "language_id": {"verdict": "de"}}  # one process per recording
    )


def test_the_run_ends_the_worker(tmp_path, monkeypatch):
    from test_audit_fixes import _Cfg, _quiet_run

    closed = []
    monkeypatch.setattr(language_id, "close", lambda: closed.append(True))
    _quiet_run(monkeypatch, [], lambda *a, **k: 0)
    assert pipeline.run_once(_Cfg(tmp_path)) == 0
    assert closed == [True]

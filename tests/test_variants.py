"""The four setups end to end (owner, 2026-11-01: verify every variant
before the Mac run), plus a fifth service added as one entry in
services.yaml.

Each runs `make demo`'s whole chain: the real pipeline, the real rclone on
a real folder, the simulated review, then translation of the German
reading and AI coding of both readings, with the pipeline's real model
client talking real HTTP to a stand-in server (tests/standin_llm.py) that
speaks the service's API. Only the speech engines are stood in for (no
models here).

Pins, per setup: every stage reached; the service and model chosen at setup
(.env), not a default, are the ones asked; the key sent is that service's
own; thinking switched off by the model's family; the invented quote
rejected; the record names the service and model; nothing reaches another
service; the VM refuses Ollama."""

from __future__ import annotations

import json
from pathlib import Path

import demo_machine
import pytest
from standin_llm import StandIn
from test_local_folder import RCLONE

from audio_to_insight import (
    coding_step,
    config,
    demo,
    llm,
    nextcloud,
    platforms,
    services,
    translate,
)

pytestmark = pytest.mark.skipif(not RCLONE, reason="rclone is not installed")


@pytest.fixture
def mac(tmp_path, monkeypatch):
    return demo_machine.prepare(tmp_path, monkeypatch)


def _point(monkeypatch, name: str, stand: StandIn) -> None:
    """The service's address, pointed at the stand-in."""
    url = stand.url if name == "ollama" else stand.api
    monkeypatch.setitem(llm.BACKENDS, name, url)
    if name == "ollama":
        monkeypatch.setenv("AUDIO_TO_INSIGHT_OLLAMA_URL", stand.url)


def _demo(capsys) -> str:
    code = demo.main([])
    out = capsys.readouterr().out
    assert code == 0, out
    assert out.count("ok  ") == 7 and "MISS" not in out
    return out


def _coding_record() -> dict:
    rows = (demo.folder() / "work" / "state" / "coding.jsonl").read_text()
    return json.loads(rows.strip().splitlines()[-1])


def _translation_row() -> dict:
    rows = (demo.folder() / "work" / "state" / "translation.jsonl").read_text()
    return [json.loads(r) for r in rows.splitlines() if '"de"' in r or "de_" in r][-1]


# -- 2. A Mac inside DKFZ, the DKFZ API ------------------------------------------


def test_a_mac_with_the_dkfz_api(mac, monkeypatch, capsys):
    stand = StandIn({"dkfz/glm-5.3-flash": None, "dkfz/text": "dkfz/glm-5.3-flash"},
                    key="itcf-key")  # fmt: skip
    _point(monkeypatch, "dkfz", stand)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "dkfz")
    monkeypatch.setenv("DKFZ_API_KEY", "itcf-key")
    try:
        _demo(capsys)
    finally:
        stand.close()
    models = {a["model"] for a in stand.asked}
    assert models == {"dkfz/glm-5.3-flash"}  # never the alias
    assert all(a["reasoning_effort"] == "low" for a in stand.asked)  # GLM: off
    assert all(a["response_format"]["type"] == "json_schema" for a in stand.asked)
    assert all(a["temperature"] == 0 and a["seed"] == 42 for a in stand.asked)
    row = _translation_row()
    assert row["backend"] == "dkfz" and row["model"] == "dkfz/glm-5.3-flash"
    assert row["thinking"] == "off" and row["flagged_lines"] == 0
    record = _coding_record()
    assert record["quotes_rejected"] >= 1 and record["coded_passages"] >= 1


# -- 3. A Mac anywhere, Blablador ----------------------------------------------


def test_a_mac_with_blablador(mac, monkeypatch, capsys):
    stand = StandIn(
        {"alias-glm-5.3-flash": "zai-org/GLM-5.3-Flash-AWQ", "alias-large": "Qwen/Q"},
        key="codebase-token",
    )
    _point(monkeypatch, "blablador", stand)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "blablador")
    monkeypatch.setenv("BLABLADOR_API_KEY", "codebase-token")
    monkeypatch.setenv("DKFZ_API_KEY", "must-not-be-used")
    try:
        _demo(capsys)
    finally:
        stand.close()
    assert {a["model"] for a in stand.asked} == {"alias-glm-5.3-flash"}
    # The switch of the model behind the alias (GLM).
    assert all(a.get("reasoning_effort") == "low" for a in stand.asked)
    row = _translation_row()
    assert row["backend"] == "blablador" and row["model"] == "alias-glm-5.3-flash"
    assert row["model_details"]["serves"] == "zai-org/GLM-5.3-Flash-AWQ"
    assert row["thinking"] == "off"


# -- 4. A Mac fully local, Ollama ----------------------------------------------


def test_a_fully_local_mac(mac, monkeypatch, capsys):
    stand = StandIn({"gemma4:e4b": None})
    _point(monkeypatch, "ollama", stand)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "ollama")
    monkeypatch.setenv("AUDIO_TO_INSIGHT_LOCAL_MODEL", "gemma4:e4b")
    try:
        out = _demo(capsys)
    finally:
        stand.close()
    assert "nothing leaves this Mac" in out
    chats = [p for p in stand.paths if p == "/api/chat"]
    assert chats and not [p for p in stand.paths if p.startswith("/v1")]
    assert all(
        a["think"] is False and a["options"]["num_ctx"] == 16384 for a in stand.asked
    )
    assert all(a["format"] != "json" for a in stand.asked)  # held to the schema
    row = _translation_row()
    assert row["backend"] == "ollama" and row["model"] == "gemma4:e4b"
    assert row["model_details"]["digest"] == "0123456789ab"


# -- 1. DKFZ's VM: the same chain with the CPU defaults --------------------------


def test_the_vm_with_the_dkfz_api(mac, monkeypatch, capsys):
    monkeypatch.setattr(platforms, "apple_gpu", lambda: False)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "docker-linux")
    stand = StandIn({"dkfz/glm-5.3-flash": None}, key="itcf-key")
    _point(monkeypatch, "dkfz", stand)
    monkeypatch.setenv("DKFZ_API_KEY", "itcf-key")  # no backend chosen: the default
    try:
        _demo(capsys)
    finally:
        stand.close()
    assert {a["model"] for a in stand.asked} == {"dkfz/glm-5.3-flash"}
    bench = (demo.folder() / "work" / "state" / "bench.jsonl").read_text()
    assert '"whisperx"' in bench and '"cpu"' in bench


def test_the_vm_refuses_a_local_model(mac, monkeypatch, capsys):
    monkeypatch.setattr(platforms, "apple_gpu", lambda: False)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "docker-linux")
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "ollama")
    assert demo.main([]) == 2
    assert "no Ollama" in capsys.readouterr().err


# -- 5. Another OpenAI-compatible service, one entry in services.yaml ------------

INSTITUTE = """
  institute:
    type: openai
    label: Institute API
    url: https://llm.example.org/v1
    key: INSTITUTE_API_KEY
    key_from: a key from the institute
    where: inside the institute
    cleared: owner, 2026-11-01 (test)
    translation_model: inst/qwen-3.8
    unknown_thinking: refuse
"""


def test_another_service_added_in_the_file(mac, monkeypatch, capsys, tmp_path):
    text = services.FILE.read_text(encoding="utf-8")
    marker = "\n  # --- A model in Ollama on this Mac."
    path = tmp_path / "services.yaml"
    path.write_text(text.replace(marker, INSTITUTE + marker), encoding="utf-8")
    monkeypatch.setattr(services, "FILE", path)
    services.catalog.cache_clear()
    # What the modules read once at start, as a fresh process would.
    monkeypatch.setattr(llm, "BACKENDS", services.urls())
    monkeypatch.setattr(llm, "LABELS", services.labels())
    monkeypatch.setattr(llm, "KEY_VARIABLES", services.key_variables())
    monkeypatch.setattr(translate, "BACKENDS", services.names())
    monkeypatch.setattr(translate, "REMOTE", services.remote())
    monkeypatch.setattr(coding_step, "REMOTE", services.remote())
    stand = StandIn({"inst/qwen-3.8": None}, key="inst-key")
    _point(monkeypatch, "institute", stand)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "institute")
    monkeypatch.setenv("INSTITUTE_API_KEY", "inst-key")
    try:
        _demo(capsys)
    finally:
        stand.close()
        services.catalog.cache_clear()
    assert {a["model"] for a in stand.asked} == {"inst/qwen-3.8"}
    assert all(
        a["chat_template_kwargs"] == {"enable_thinking": False} for a in stand.asked
    )  # Qwen's switch
    row = _translation_row()
    assert row["backend"] == "institute"


def test_a_wrong_key_is_one_clear_line(mac, monkeypatch, capsys):
    stand = StandIn({"alias-glm-5.3-flash": None}, key="right")
    _point(monkeypatch, "blablador", stand)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "blablador")
    monkeypatch.setenv("BLABLADOR_API_KEY", "wrong")
    try:
        assert demo.main([]) == 3
    finally:
        stand.close()
    report = (
        demo.folder() / "projects" / demo.PROJECT / "Processing" / "RUN_REPORT.txt"
    ).read_text()
    assert "refuses this key" in report and "Codebase token" in report
    assert not stand.asked  # no text sent


def test_config_reads_the_choice_at_load(mac, monkeypatch):
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "blablador")
    path = Path(demo.__file__).resolve().parents[2] / "config" / "config.example.yaml"
    loaded = config.Config.load(path)
    assert loaded.translation.backend == loaded.coding.backend == "blablador"
    assert loaded.translation.model == "alias-glm-5.3-flash"


def test_english_is_never_waiting_and_never_fetched_again(mac, monkeypatch, capsys):
    """Found 2026-11-01 by this end-to-end run: the report listed the
    English reading as "not translated yet" for ever, and every run
    downloaded it again (with a lock note) only to skip it."""
    from audio_to_insight import pipeline

    stand = StandIn({"alias-glm-5.3-flash": None}, key="t")
    _point(monkeypatch, "blablador", stand)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "blablador")
    monkeypatch.setenv("BLABLADOR_API_KEY", "t")
    try:
        _demo(capsys)
        project = demo.folder() / "projects" / demo.PROJECT
        report = (project / "Processing" / "RUN_REPORT.txt").read_text()
        waiting = report.split("Corrected, not translated yet", 1)
        assert len(waiting) == 1 or "en_transcript" not in waiting[1]
        fetched = []
        real = nextcloud.download

        def download(remote, local_dir):
            fetched.append(remote)
            return real(remote, local_dir)

        monkeypatch.setattr(nextcloud, "download", download)
        pipeline.run_once(config.Config.load(demo.folder() / "config.yaml"))
    finally:
        stand.close()
    assert not [f for f in fetched if "en_transcript_CORRECTED" in f]
    report = (project / "Processing" / "RUN_REPORT.txt").read_text()
    assert "Corrected, not translated yet" not in report


def _dkfz_demo(monkeypatch, capsys, expect=0):
    stand = StandIn({"dkfz/glm-5.3-flash": None}, key="k")
    _point(monkeypatch, "dkfz", stand)
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    try:
        code = demo.main([])
    finally:
        stand.close()
    out = capsys.readouterr().out
    assert code == expect, out
    return demo.folder() / "projects" / demo.PROJECT


def test_the_records_are_copied_and_the_machine_leaves_its_note(
    mac, monkeypatch, capsys
):
    from audio_to_insight import presence

    project = _dkfz_demo(monkeypatch, capsys)
    records = project / "Processing" / "_records" / presence.host()
    rows = {p.name: p.read_text() for p in records.glob("*.jsonl")}
    assert set(rows) == {"bench.jsonl", "translation.jsonl", "coding.jsonl"}
    for text in rows.values():  # this project's rows only, numbers and names
        assert all(json.loads(r)["project"] == demo.PROJECT for r in text.splitlines())
        assert "Ich habe" not in text and "children" not in text
    note = (project / "Processing" / "_machines" / f"{presence.host()}.txt").read_text()
    assert "Last run:" in note and ": ok" in note
    # The report names the unchanged review (the demo copies the DOCX as is).
    report = (project / "Processing" / "RUN_REPORT.txt").read_text()
    assert "not one word differs from the machine transcript" in report


def test_a_silent_machine_is_named_in_the_report(mac, monkeypatch, capsys):
    import os
    import time

    from audio_to_insight import pipeline

    project = _dkfz_demo(monkeypatch, capsys)
    other = project / "Processing" / "_machines" / "the-vm.txt"
    other.write_text("audio-to-insight on the-vm\n")
    old = time.time() - 3 * 24 * 3600
    os.utime(other, (old, old))
    stand = StandIn({"dkfz/glm-5.3-flash": None}, key="k")
    _point(monkeypatch, "dkfz", stand)
    try:
        pipeline.run_once(config.Config.load(demo.folder() / "config.yaml"))
    finally:
        stand.close()
    report = (project / "Processing" / "RUN_REPORT.txt").read_text()
    assert "MACHINE SILENT" in report and "the-vm: no run since" in report


def test_a_full_disk_waits_and_blames_nothing(mac, monkeypatch, capsys):
    import shutil
    from collections import namedtuple

    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**12, 10**12, 10**9))
    project = _dkfz_demo(monkeypatch, capsys, expect=3)
    report = (project / "Processing" / "RUN_REPORT.txt").read_text()
    assert "not enough free disk space" in report
    assert not list((project / "Processing").rglob("*.failed.json"))
    assert not list((project / "Processing").rglob("*.lock"))

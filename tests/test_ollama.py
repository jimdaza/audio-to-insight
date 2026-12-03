"""The local translation backend (translate.Ollama; owner, 2026-10-30): a
model in Ollama on this Mac, through Ollama's own API, against a stand-in
Ollama server here (real HTTP, no model).

Pins: only a local address and never Ollama's cloud models; the model must
be pulled and is recorded by digest and quantization; instructed models get
the same rules and JSON schema as the DKFZ API, thinking off; nothing else
(owner, 2026-10-30: one way to translate); every Mac run of it stays
awake (caffeinate)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from test_translate import ARABIC, _english, _transcript

from audio_to_insight import llm, translate
from audio_to_insight.config import Config, ConfigError

REPO = Path(__file__).resolve().parent.parent
MODEL = "gemma4:e4b"


class Stand:
    """What the stand-in Ollama knows and was asked."""

    def __init__(self):
        self.models = [{"name": MODEL, "model": MODEL, "digest": "abc123def456789"}]
        self.remote = False
        self.refuse_think = False
        self.asked: list[dict] = []


@pytest.fixture
def ollama():
    stand = Stand()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, code=200):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/version":
                return self._send({"version": "0.40.1"})
            return self._send({"models": stand.models})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/show":
                shown = {
                    "details": {
                        "parameter_size": "4.5B",
                        "quantization_level": "Q8_0",
                        "family": "gemma4",
                        "format": "gguf",
                    }
                }
                if stand.remote:
                    shown["remote_host"] = "https://ollama.com:443"
                return self._send(shown)
            stand.asked.append(body)
            if "think" in body and stand.refuse_think:
                return self._send(
                    {"error": f'"{MODEL}" does not support thinking'}, 400
                )
            user = body["messages"][-1]["content"]
            ask = json.loads(user)
            lines = [{"id": x["id"], "text": _english(x["text"])} for x in ask["lines"]]
            content = json.dumps({"source_language": "ar", "lines": lines})
            return self._send(
                {
                    "message": {"role": "assistant", "content": content},
                    "done_reason": "stop",
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                }
            )

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stand.url = f"http://127.0.0.1:{server.server_port}"
    yield stand
    server.shutdown()


def _backend(stand, **kw):
    return translate.Ollama(model=kw.pop("model", MODEL), url=stand.url, **kw)


class TestOnlyThisMac:
    @pytest.mark.parametrize("model", ["gpt-oss:120b-cloud", "qwen3.5:cloud"])
    def test_cloud_models_are_refused(self, model):
        with pytest.raises(translate.TranslationError, match="leave this Mac"):
            translate.Ollama(model=model)

    def test_another_address_is_refused(self):
        with pytest.raises(translate.TranslationError, match="not on this Mac"):
            translate.Ollama(model=MODEL, url="http://192.168.1.20:11434")

    def test_a_model_that_runs_in_the_cloud_is_refused(self, ollama):
        ollama.remote = True
        with pytest.raises(translate.TranslationError, match="cloud"):
            _backend(ollama).check_model()

    def test_the_model_must_be_named_and_pulled(self, ollama):
        with pytest.raises(translate.TranslationError, match="ollama list"):
            translate.Ollama(model="")
        with pytest.raises(translate.TranslationError, match="ollama pull qwen3.5:9b"):
            _backend(ollama, model="qwen3.5:9b").check_model()

    def test_ollama_not_running_says_what_to_do(self):
        backend = translate.Ollama(model=MODEL, url="http://127.0.0.1:9")
        with pytest.raises(translate.TranslationError, match="open the Ollama app"):
            backend.check_model()


def test_an_instructed_model_gets_our_rules_and_the_schema(ollama, tmp_path):
    source = _transcript(tmp_path, ARABIC)
    out, result = translate.translate_file(source, tmp_path / "out", _backend(ollama))
    body = ollama.asked[0]
    assert body["format"] == translate.SCHEMA
    assert body["think"] is False and body["stream"] is False
    assert body["options"] == {
        "temperature": 0,
        "seed": llm.SEED,
        "num_ctx": llm.OLLAMA_CONTEXT,
    }
    assert body["messages"][0]["content"] == translate.PROMPTS[translate.PROMPT_VERSION]
    lines = [u.text for u in translate.read_source(out).units if u.kind == "line"]
    assert "I have 3 children" in lines
    # Exactly which build ran: Ollama's tags move, the digest does not.
    row = result.row()
    assert row["backend"] == "ollama" and row["model"] == MODEL
    assert row["model_details"]["digest"] == "abc123def456"
    assert row["model_details"]["quantization"] == "Q8_0"
    assert (row["tokens_in"], row["tokens_out"]) == (100, 20)
    from docx import Document

    header = "\n".join(p.text for p in Document(str(out)).paragraphs[:12])
    assert "this Mac (Ollama)" in header and "digest abc123def456" in header


def test_a_model_without_thinking_is_asked_again_without_the_switch(ollama, tmp_path):
    ollama.refuse_think = True
    source = _transcript(tmp_path, ARABIC)
    out, _ = translate.translate_file(source, tmp_path / "out", _backend(ollama))
    assert out is not None
    assert "think" in ollama.asked[0] and "think" not in ollama.asked[1]
    assert all("think" not in body for body in ollama.asked[1:])  # not again


def test_one_way_to_translate_for_every_backend():
    """Owner, 2026-10-30: the same rules, answer format and checks as on
    the DKFZ API; translation-only models (no rules) are not candidates."""
    with pytest.raises(translate.TranslationError, match="unknown prompt"):
        translate.Ollama(model=MODEL, prompt="plain-1")
    assert not hasattr(translate, "PLAIN")


def test_the_command_line_takes_backend_model_window(ollama, tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO_TO_INSIGHT_OLLAMA_URL", ollama.url)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(tmp_path / "home"))
    folder = tmp_path / "in"
    folder.mkdir()
    _transcript(folder, ARABIC)
    code = translate.main(
        [str(folder), "--backend", "ollama", "--model", MODEL, "--window", "3",
         "--out-dir", str(tmp_path / "out")]
    )  # fmt: skip
    assert code == 0
    assert (tmp_path / "out" / "REC001_transcript_TRANSLATED.docx").exists()
    assert translate.main([str(folder), "--backend", "ollama"]) == 1  # no model


class TestInTheRun:
    def _load(self, tmp_path, monkeypatch, text):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (tmp_path / "home" / "state").mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(tmp_path / "home"))
        cfg = tmp_path / "c.yaml"
        cfg.write_text("nextcloud: {remote: nc}\n" + text, encoding="utf-8")
        return Config.load(cfg).translation

    def test_a_local_model_can_be_the_runs_backend(self, tmp_path, monkeypatch):
        tr = self._load(
            tmp_path,
            monkeypatch,
            "translation: {backend: ollama, model: 'gemma4:12b', window: 20}\n",
        )
        assert (tr.backend, tr.model, tr.prompt, tr.window) == (
            "ollama",
            "gemma4:12b",
            translate.PROMPT_VERSION,
            20,
        )

    @pytest.mark.parametrize(
        "text, says",
        [
            ("translation: {backend: ollama, model: 'x:cloud'}\n", "leave this Mac"),
            ("translation: {backend: ollama, model: m, prompt: plain-1}\n", "prompt"),
            ("translation: {backend: deepl}\n", "translation.backend"),
        ],
    )
    def test_what_is_refused(self, tmp_path, monkeypatch, text, says):
        with pytest.raises(ConfigError, match=says):
            self._load(tmp_path, monkeypatch, text)


def test_the_comparison_keeps_the_mac_awake():
    native = (REPO / "scripts" / "native.sh").read_text()
    case = native.split("  translate-compare)", 1)[1].split(";;", 1)[0]
    assert "exec caffeinate -i bash -c" in case
    assert "--backend ollama" in case and "compare/" in case
    assert (
        "translate-file)" in native
        and 'exec caffeinate -i "$VENV/bin/python"' in native
    )


def test_the_vm_has_no_ollama(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "docker-linux")
    with pytest.raises(ConfigError, match="no Ollama"):
        TestInTheRun()._load(
            tmp_path, monkeypatch, "translation: {backend: ollama, model: m}\n"
        )

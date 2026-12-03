from __future__ import annotations

import pytest

from audio_to_insight import llm
from audio_to_insight.llm import Client, CloudNotAllowed, LLMError, parse_json_object


class TestCloudGuard:
    def test_local_ollama_is_fine(self):
        assert Client(model="m").local

    def test_blablador_refused_without_allow_cloud(self, monkeypatch):
        monkeypatch.setenv("BLABLADOR_API_KEY", "k")
        with pytest.raises(CloudNotAllowed):
            Client(model="m", backend="blablador")

    def test_any_remote_url_refused_whatever_the_backend_name(self):
        with pytest.raises(CloudNotAllowed):
            Client(
                model="m",
                backend="ollama",
                base_url="http://gpu-box.example.org:11434/v1",
            )

    def test_cloud_allowed_explicitly(self, monkeypatch):
        monkeypatch.setenv("BLABLADOR_API_KEY", "k")
        client = Client(model="m", backend="blablador", allow_cloud=True)
        assert not client.local and client.api_key == "k"

    def test_blablador_needs_a_key(self, monkeypatch):
        monkeypatch.delenv("BLABLADOR_API_KEY", raising=False)
        with pytest.raises(LLMError, match="BLABLADOR_API_KEY"):
            Client(model="m", backend="blablador", allow_cloud=True)


class TestParseJson:
    @pytest.mark.parametrize(
        "text",
        [
            '{"a": 1}',
            '```json\n{"a": 1}\n```',
            'Sure! Here it is: {"a": 1} Hope it helps.',
        ],
    )
    def test_variants(self, text):
        assert parse_json_object(text) == {"a": 1}

    @pytest.mark.parametrize("text", ["no json here", "[1, 2]", "{broken"])
    def test_failures(self, text):
        with pytest.raises(LLMError):
            parse_json_object(text)


def test_chat_json_sends_deterministic_settings(monkeypatch):
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    sent = {}

    def fake_post(self, url, payload):
        sent.update(url=url, payload=payload)
        return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    monkeypatch.setattr(llm.Client, "_post", fake_post)
    client = Client(model="dkfz/glm-test", backend="dkfz", allow_cloud=True)
    assert client.chat_json("sys", "user") == {"ok": True}
    assert sent["url"] == "https://llm-api.aic.dkfz.de/v1/chat/completions"
    assert sent["payload"]["temperature"] == 0.0 and sent["payload"]["seed"] == 42
    assert sent["payload"]["model"] == "dkfz/glm-test"
    assert sent["payload"]["reasoning_effort"] == "low"  # thinking off
    assert client.calls == 1


def test_ollama_gets_the_same_settings_and_a_full_context(monkeypatch):
    """The kickstart once reached Ollama through its OpenAI API, with
    Ollama's default context, which cuts a long request off silently."""
    sent = {}

    def fake(self, path, body=None, timeout=60):
        sent.update(path=path, body=body)
        return {"message": {"content": '{"ok": true}'}, "done_reason": "stop"}

    monkeypatch.setattr(llm.Client, "_ollama", fake)
    client = Client(model="gemma4:e4b", base_url="http://localhost:11434/v1")
    assert client.base_url == "http://localhost:11434"  # its own API, not /v1
    assert client.chat_json("sys", "user") == {"ok": True}
    assert sent["path"] == "/api/chat"
    assert sent["body"]["options"] == {
        "temperature": 0.0,
        "seed": 42,
        "num_ctx": llm.OLLAMA_CONTEXT,
    }
    assert sent["body"]["think"] is False and sent["body"]["format"] == "json"


def test_no_error_quotes_the_answer():
    """Errors reach the log; an answer is interview content."""
    for text in ("Participant said: I left the clinic", "{Participant said: broken"):
        try:
            parse_json_object(text)
        except LLMError as exc:
            assert "Participant" not in str(exc)


def test_one_client_for_every_use():
    """Translation, coding in the run and the evaluation (owner, 2026-10-31)."""
    from pathlib import Path

    src = Path(llm.__file__).resolve().parents[1]
    assert not (src / "analysis" / "llm.py").exists()
    for module in ("audio_to_insight/translate.py", "analysis/coding.py"):
        text = (src / module).read_text()
        assert "llm.Client(" in text and "urllib.request" not in text


def test_connection_errors_are_types_not_words(monkeypatch):
    """Owner, 2026-11-01: "the service is gone" is one test for every
    caller (llm.unreachable), through any wrapping, never words in a
    message; a time-out is told apart (it counts against a file)."""
    import urllib.error

    from audio_to_insight import llm, translate

    monkeypatch.setenv("DKFZ_API_KEY", "k")
    client = llm.Client(model="dkfz/glm-test", backend="dkfz", allow_cloud=True)

    def refused(request, timeout=None):
        raise urllib.error.URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", refused)
    try:
        client.chat_json("s", "u")
    except llm.LLMError as exc:
        caught = exc
    assert isinstance(caught, llm.Unreachable) and llm.unreachable(caught)
    wrapped = translate.TranslationError("DKFZ API: ...")
    wrapped.__cause__ = caught
    assert llm.unreachable(wrapped) and not llm.timed_out(wrapped)

    def slow(request, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm.urllib.request, "urlopen", slow)
    try:
        client.chat_json("s", "u")
    except llm.LLMError as exc:
        caught = exc
    assert llm.timed_out(caught) and not llm.unreachable(caught)
    # The same words in a plain error no longer count.
    assert not llm.unreachable(llm.LLMError("cannot reach anything"))


def test_a_lost_connection_stops_coding_and_blames_no_file():
    from analysis import coding
    from audio_to_insight import llm

    class Gone:
        model, base_url, local = "m", "http://127.0.0.1:1", True
        calls, seconds, prompt_tokens, completion_tokens = 0, 0.0, 0, 0
        details: dict = {}  # noqa: RUF012

        def settings(self):
            return {"model": "m"}

        def chat_json(self, system, user, schema=None):
            raise llm.Unreachable("cannot reach http://127.0.0.1:1")

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        coder = coding.Coder(Gone(), Path(tmp), "x")
        text = "[00:00:01 - 00:00:02] SPEAKER_00: hello there\n"
        transcript = coding.Transcript(
            interview="i",
            language="english",
            code="en",
            path=Path(tmp) / "x.docx",
            text=text,
            keys=["00:00:01"],
            line_starts=[0],
            sha256="0",
        )
        run = coding.Run("m", "whole", "english")
        try:
            coding.code_run(coder, run, [transcript])
        except llm.Unreachable:
            stopped = True
        else:
            stopped = False
    assert stopped and run.failed == 0

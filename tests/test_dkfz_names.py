"""DKFZ's model names from 11.11.26 (ITCF's notice, owner, 2026-10-31).

Pins: a model only by its fixed name, dkfz/<model-name> (manufacturer
names and the old aliases are switched off there); the four aliases DKFZ
repoints (dkfz/default, dkfz/text, dkfz/small-coding, dkfz/complex) are
refused, as every alias is; the utilities (embeddings, the reranker) are not
chat models; DKFZ's Whisper is speech recognition on a server and never
used (hard rule 1); config.yaml is refused at load, before a run; the
default is dkfz/glm-5.3-flash; a per-minute limit (100 requests, 500,000
tokens a minute) whose reset is a minute away is waited out, a far one
stops the run."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

from audio_to_insight import llm, translate
from audio_to_insight.config import ConfigError


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("DKFZ_API_KEY", "key-from-itcf")


def test_the_default_is_dkfz_s_fixed_name():
    assert translate.DKFZ_MODEL == "dkfz/glm-5.3-flash"
    assert translate.DKFZ().extra == {"reasoning_effort": "low"}


@pytest.mark.parametrize(
    "name", ["dkfz/default", "dkfz/text", "dkfz/small-coding", "dkfz/complex"]
)
def test_the_repointed_aliases_are_refused(name):
    with pytest.raises(llm.LLMError, match="alias the DKFZ API moves"):
        llm.Client(model=name, backend="dkfz", allow_cloud=True)


@pytest.mark.parametrize(
    "name",
    [
        "zai-org/GLM-5.3-Flash",
        "google/gemma-4-31B-it",
        "gemma-4-31B-it-without-reasoning",
        "advanced",
        "frontier",
        "basic-linguistic",
    ],
)
def test_names_switched_off_on_11_11_are_refused_with_the_new_form(name):
    with pytest.raises(llm.LLMError, match="dkfz/<model-name>"):
        llm.Client(model=name, backend="dkfz", allow_cloud=True)


@pytest.mark.parametrize(
    "name",
    [
        "dkfz/deepset-mxbai-embed-de-large-v1",
        "dkfz/e5-mistral-7b-instruct",
        "dkfz/bge-reranker-v2-m3",
    ],
)
def test_the_utilities_are_not_chat_models(name):
    with pytest.raises(llm.LLMError, match="not a chat model"):
        llm.Client(model=name, backend="dkfz", allow_cloud=True)


@pytest.mark.parametrize("backend", ["dkfz", "blablador"])
def test_speech_recognition_on_a_server_never(backend, monkeypatch):
    monkeypatch.setenv("BLABLADOR_API_KEY", "t")
    with pytest.raises(llm.LLMError, match="speech recognition on a server"):
        llm.Client(model="dkfz/whisper-large-v3", backend=backend, allow_cloud=True)


def _config(tmp_path, monkeypatch, text):
    from audio_to_insight.config import Config

    monkeypatch.delenv("AUDIO_TO_INSIGHT_RUNTIME", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    (tmp_path / "home" / "state").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(tmp_path / "home"))
    path = tmp_path / "config.yaml"
    path.write_text("nextcloud: {remote: nc}\n" + text, encoding="utf-8")
    return Config.load(path)


@pytest.mark.parametrize(
    "text, says",
    [
        ("translation: {model: zai-org/GLM-5.3-Flash}\n", "dkfz/<model-name>"),
        ("translation: {model: dkfz/text}\n", "alias the DKFZ API moves"),
        ("coding: {model: dkfz/default}\n", "alias the DKFZ API moves"),
        ("coding: {model: dkfz/bge-reranker-v2-m3}\n", "not a chat model"),
        ("coding: {model: dkfz/whisper-large-v3}\n", "speech recognition"),
    ],
)
def test_config_yaml_is_refused_at_load(tmp_path, monkeypatch, text, says):
    with pytest.raises(ConfigError, match=says):
        _config(tmp_path, monkeypatch, text)


def test_config_yaml_takes_the_fixed_names(tmp_path, monkeypatch):
    config = _config(
        tmp_path,
        monkeypatch,
        "translation: {}\ncoding: {model: dkfz/Qwen3.8-flash-next}\n",
    )
    assert config.translation.model == "dkfz/glm-5.3-flash"
    assert config.coding.model == "dkfz/Qwen3.8-flash-next"


def _limited(reset: datetime, monkeypatch):
    """The API answers 429 once, naming its reset, then answers."""
    stamp = reset.strftime("%Y-%m-%d %H:%M:%S UTC")
    body = (
        "Rate limit exceeded for api_key: hashed. Limit type: tokens. Current "
        f"limit: 500000, Remaining: 0. Limit resets at: {stamp}"
    )
    calls = []

    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many", {}, io.BytesIO(body.encode())
            )
        return Answer(
            json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    return calls, stamp


def test_a_reset_a_minute_away_is_waited_out(monkeypatch):
    waited = []
    monkeypatch.setattr(llm.time, "sleep", waited.append)
    calls, _ = _limited(datetime.now(timezone.utc) + timedelta(seconds=40), monkeypatch)
    client = llm.Client(model=translate.DKFZ_MODEL, backend="dkfz", allow_cloud=True)
    client._post(client.base_url + "/chat/completions", {"model": client.model})
    assert len(calls) == 2 and len(waited) == 1 and 30 <= waited[0] <= 42


def test_a_reset_hours_away_stops_the_run(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("waited hours"))
    calls, stamp = _limited(
        datetime.now(timezone.utc) + timedelta(hours=3), monkeypatch
    )
    client = llm.Client(model=translate.DKFZ_MODEL, backend="dkfz", allow_cloud=True)
    with pytest.raises(llm.RateLimited, match=stamp):
        client._post(client.base_url + "/chat/completions", {"model": client.model})
    assert len(calls) == 1


def test_a_name_off_only_by_case_is_named_never_used(monkeypatch):
    """DKFZ's exact spelling is confirmed only on the Mac (make models):
    a near miss says what is there, and is never used in its place."""
    client = llm.Client(model=translate.DKFZ_MODEL, backend="dkfz", allow_cloud=True)
    monkeypatch.setattr(
        client, "_model_entries", lambda: [{"id": "dkfz/GLM-5.3-Flash"}]
    )
    with pytest.raises(llm.ModelMissing, match=r"did you mean dkfz/GLM-5\.3-Flash\?"):
        client.check_model()


def test_unreachable_says_where_the_service_answers(monkeypatch):
    backend = translate.DKFZ()

    def away():
        raise llm.Unreachable("cannot reach https://llm-api.aic.dkfz.de/v1/models")

    monkeypatch.setattr(backend.client, "check_model", away)
    with pytest.raises(translate.TranslationError, match="only inside DKFZ's network"):
        backend.check_model()


def test_a_service_without_a_model_is_not_configured(tmp_path, monkeypatch):
    """A new entry in services.yaml with no translation model yet: config
    loads (transcription goes on), the report says what is missing."""
    from audio_to_insight import services, translate_step

    monkeypatch.setattr(services, "translation_model", lambda name: "")
    config = _config(tmp_path, monkeypatch, "")
    assert config.translation.model == ""
    assert "translation_model in config/services.yaml" in translate_step.no_model(
        "dkfz"
    )

"""Helmholtz Blablador as a third backend (owner, 2026-10-31: a
collaborator outside DKFZ), against a stand-in of its OpenAI-compatible API
here (real HTTP, no model).

Pins: the official address; only when named (never a default or a
fallback); a model must be named, and the model behind its alias is
recorded in the row and the DOCX header; thinking is switched off by the
family of the model behind the alias; a server that refuses json_schema is
asked once more for plain JSON, and every line is still checked; its key is
its own ("not configured" names it); the coding evaluation takes it too."""

from __future__ import annotations

import pytest
from docx import Document
from standin_llm import StandIn
from test_translate import ARABIC, _english, _transcript

from audio_to_insight import llm, translate, translate_step

ALIAS = "alias-large"
ROOT = "Qwen/Qwen3.8-Flash-Next-NVFP4"


@pytest.fixture
def blablador(monkeypatch):
    """The shared stand-in (tests/standin_llm.py) as Blablador: one alias
    with a model behind it, its key, Arabic translated."""
    monkeypatch.setenv("BLABLADOR_API_KEY", "codebase-token")
    stand = StandIn(
        {ALIAS: ROOT}, key="codebase-token", english=_english, language="ar"
    )
    yield stand
    stand.close()


def test_the_official_address():
    """From its API guide (sdlaml.pages.jsc.fz-juelich.de, 2026-10-31)."""
    assert llm.BACKENDS["blablador"] == "https://api.blablador.fz-juelich.de/v1"


def test_it_is_used_only_when_chosen(monkeypatch):
    """Never a fallback: dkfz unless the command names Blablador or make
    setup chose it for this machine (AUDIO_TO_INSIGHT_BACKEND)."""
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    monkeypatch.setenv("BLABLADOR_API_KEY", "t")
    monkeypatch.delenv("AUDIO_TO_INSIGHT_BACKEND", raising=False)
    assert translate.backend_for(None, False, translate.PROMPT_VERSION).name == "dkfz"
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "blablador")
    chosen = translate.backend_for(None, False, translate.PROMPT_VERSION)
    assert chosen.name == "blablador"


def test_its_model_is_the_closest_to_dkfz_s(monkeypatch):
    """Owner, 2026-10-31: the collaborator works on Blablador only, on the
    closest equivalent of DKFZ's GLM 5.3 Flash (services.yaml)."""
    monkeypatch.setenv("BLABLADOR_API_KEY", "t")
    assert translate.BLABLADOR_MODEL == "alias-glm-5.3-flash"
    assert translate.Blablador().model == "alias-glm-5.3-flash"
    assert translate.Blablador().extra == {"reasoning_effort": "low"}  # GLM


def test_a_file_translated_through_blablador(blablador, tmp_path):
    backend = translate.Blablador(model=ALIAS, url=blablador.api)
    out, result = translate.translate_file(
        _transcript(tmp_path, ARABIC), tmp_path / "out", backend
    )
    body = blablador.asked[0]
    assert body["model"] == ALIAS
    assert body["response_format"]["type"] == "json_schema"
    # Thinking off by the family of the model behind the alias (Qwen).
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    row = result.row()
    assert row["backend"] == "blablador" and row["thinking"] == "off"
    assert row["model_details"]["serves"] == ROOT
    assert (row["tokens_in"], row["tokens_out"]) == (
        100 * row["calls"],
        20 * row["calls"],
    )
    header = "\n".join(p.text for p in Document(str(out)).paragraphs[:12])
    assert "Blablador (127.0.0.1)" in header and ROOT in header


def test_a_server_without_json_schema_is_asked_for_plain_json(blablador, tmp_path):
    blablador.refuse_schema = True
    backend = translate.Blablador(model=ALIAS, url=blablador.api)
    _, result = translate.translate_file(
        _transcript(tmp_path, ARABIC), tmp_path / "o", backend
    )
    kinds = [b["response_format"]["type"] for b in blablador.asked]
    assert kinds[:2] == ["json_schema", "json_object"]
    assert set(kinds[1:]) == {"json_object"}  # not asked with the schema again
    assert sum(result.flagged.values()) == 0  # every line checked as always
    assert "json_object" in backend.client.settings()["answer_format"]


def test_its_key_is_its_own(monkeypatch):
    monkeypatch.delenv("BLABLADOR_API_KEY", raising=False)
    with pytest.raises(translate.TranslationError, match="BLABLADOR_API_KEY"):
        translate.Blablador(model=ALIAS)
    assert "BLABLADOR_API_KEY" in translate_step.not_configured("blablador")


def test_config_takes_it_with_or_without_a_model(tmp_path, monkeypatch):
    from test_ollama import TestInTheRun

    from audio_to_insight.config import ConfigError

    tr = TestInTheRun()._load(
        tmp_path, monkeypatch, "translation: {backend: blablador, model: alias-large}\n"
    )
    assert (tr.backend, tr.model) == ("blablador", ALIAS)
    tr = TestInTheRun()._load(
        tmp_path, monkeypatch, "translation: {backend: blablador}\n"
    )
    assert tr.model == "alias-glm-5.3-flash"  # services.yaml
    # Chosen at make setup: no backend in config.yaml at all.
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "blablador")
    tr = TestInTheRun()._load(tmp_path, monkeypatch, "")
    assert (tr.backend, tr.model) == ("blablador", "alias-glm-5.3-flash")
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "openai")
    with pytest.raises(ConfigError, match="AUDIO_TO_INSIGHT_BACKEND"):
        TestInTheRun()._load(tmp_path, monkeypatch, "")


def test_the_coding_evaluation_takes_it(blablador, monkeypatch):
    from analysis import coding_eval

    monkeypatch.setitem(llm.BACKENDS, "blablador", blablador.api)
    client = coding_eval.remote_client(ALIAS, "blablador")
    assert client.details["serves"] == ROOT
    assert client.extra == {"chat_template_kwargs": {"enable_thinking": False}}
    with pytest.raises(coding_eval.EvalError):
        coding_eval.remote_client(ALIAS, "openai")


def test_a_short_throttle_is_waited_out(blablador, tmp_path, monkeypatch):
    """Blablador limits requests per minute (10 a minute for alias-large,
    for users outside FZJ) and answers 429: wait, then go on."""
    waited = []
    monkeypatch.setattr(llm.time, "sleep", waited.append)
    blablador.throttle = ["7"]
    backend = translate.Blablador(model=ALIAS, url=blablador.api)
    out, _ = translate.translate_file(
        _transcript(tmp_path, ARABIC), tmp_path / "out", backend
    )
    assert out.exists() and waited == [7]


def test_a_long_throttle_stops_like_a_used_up_limit(blablador, tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("waited an hour"))
    blablador.throttle = ["1200"]
    backend = translate.Blablador(model=ALIAS, url=blablador.api)
    with pytest.raises(translate.QuotaReached, match="throttled for 1200 s"):
        translate.translate_file(_transcript(tmp_path, ARABIC), tmp_path / "o", backend)


@pytest.mark.parametrize(
    "name",
    ["alias-embeddings", "gpt-3.5-turbo", "alias-anonymizer", "alias-image",
     "alias-qwen3-8b-reranking", "text-davinci-003"],
)  # fmt: skip
def test_names_that_are_not_chat_models_are_refused(name, monkeypatch):
    """gpt-3.5-turbo is Blablador's name for its embeddings model; the
    anonymizer is not used (de-identification is the reviewer's step)."""
    monkeypatch.setenv("BLABLADOR_API_KEY", "k")
    with pytest.raises(translate.TranslationError, match="not a chat model"):
        translate.Blablador(model=name)


@pytest.mark.parametrize(
    "root, extra, state",
    [
        ("openai/gpt-oss-120b", {"reasoning_effort": "low"}, "low"),
        ("Qwen/Qwen3.8-27B-FP8", {"chat_template_kwargs": {"enable_thinking": False}}, "off"),
        ("MiniMaxAI/MiniMax-M2.7", {}, "model default"),
    ],
)  # fmt: skip
def test_thinking_follows_the_model_behind_the_alias(blablador, root, extra, state):
    blablador.models[ALIAS] = root
    client = llm.Client(
        model=ALIAS, backend="blablador", base_url=blablador.api, allow_cloud=True
    )
    client.check_model()
    assert client.extra == extra and client.thinking_state == state

"""config/services.yaml, the one place for what DKFZ's IT and Blablador
decide (owner, 2026-10-31), and make services.

Pins: the client, translation and the scripts take every service fact
from it (no second copy of an address or a model name); a mistake in it
stops at once with the file named; the services check says ok, FAIL, warn
or -- and sends no text; Blablador's model is the closest equivalent of
DKFZ's; the backend chosen at make setup decides when config.yaml names
none, and only then."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from test_blablador import ALIAS, ROOT, blablador  # noqa: F401 - the fixture

from audio_to_insight import llm, services, translate

REPO = Path(__file__).resolve().parent.parent


def test_the_file_is_read_and_checked():
    assert services.FILE == REPO / "config" / "services.yaml"
    assert services.urls()["dkfz"] == "https://llm-api.aic.dkfz.de/v1"
    assert services.urls()["blablador"] == "https://api.blablador.fz-juelich.de/v1"
    assert services.translation_model("dkfz") == "dkfz/glm-5.3-flash"
    assert services.translation_model("blablador") == "alias-glm-5.3-flash"
    assert services.strict_thinking("dkfz") and not services.strict_thinking(
        "blablador"
    )


def test_the_client_and_translation_take_it_from_there():
    assert llm.BACKENDS == services.urls()
    assert llm.KEY_VARIABLES == {
        "dkfz": "DKFZ_API_KEY",
        "blablador": "BLABLADOR_API_KEY",
    }
    assert llm.NO_THINKING == services.thinking_off()
    assert (llm.THROTTLE_WAIT_MAX, llm.THROTTLE_RETRIES) == services.throttle()
    assert translate.DKFZ_MODEL == services.translation_model("dkfz")


def test_no_second_copy_of_a_service_fact_in_the_code():
    """An address or a model name written in the code would be missed when
    the IT team changes it. Only services.yaml names them (and setup.sh,
    which runs before Python exists: checked below)."""
    names = [
        "llm-api.aic.dkfz.de",
        "api.blablador.fz-juelich.de",
        "dkfz/glm-5.3-flash",
        "alias-glm-5.3-flash",
    ]
    for path in (REPO / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        code = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        )
        # Docstrings and messages may name them; assignments may not.
        for name in names:
            assert not re.search(rf"=\s*[\"'][^\"']*{re.escape(name)}", code), (
                path,
                name,
            )


def _shell(*args: str) -> str:
    import subprocess

    return subprocess.run(
        ["bash", "-c", '. scripts/services.sh; "$@"', "bash", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_the_shell_reads_the_file_as_python_does():
    """setup.sh reads services.yaml before Python exists (scripts/
    services.sh): the same names, types and fields."""
    assert _shell("svc_names").split() == list(services.names())
    assert _shell("svc_names", "openai").split() == list(services.remote())
    for name in services.names():
        for key in ("label", "url", "key", "where", "key_from", "translation_model"):
            assert _shell("svc_field", name, key) == str(services.field(name, key))
    setup = (REPO / "scripts" / "setup.sh").read_text()
    assert "llm-api.aic.dkfz.de" not in setup and "fz-juelich" not in setup


def _with(tmp_path, monkeypatch, text):
    path = tmp_path / "services.yaml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(services, "FILE", path)
    services.catalog.cache_clear()


ANOTHER = """
  institute:
    type: openai
    label: Institute API
    url: https://llm.example.org/v1
    key: INSTITUTE_API_KEY
    where: inside the institute
    cleared: owner, 2026-10-31 (test)
    translation_model: inst/model-1
"""


def test_another_openai_service_is_one_entry(tmp_path, monkeypatch):
    text = services.FILE.read_text(encoding="utf-8")
    marker = "\n  # --- A model in Ollama on this Mac."
    _with(tmp_path, monkeypatch, text.replace(marker, ANOTHER + marker))
    try:
        assert services.remote() == ("dkfz", "blablador", "institute")
        assert services.translation_model("institute") == "inst/model-1"
        assert services.key_variables()["institute"] == "INSTITUTE_API_KEY"
        assert services.strict_thinking("institute")  # refuse unknown, by default
    finally:
        services.catalog.cache_clear()


def test_a_service_nobody_cleared_is_refused(tmp_path, monkeypatch):
    text = services.FILE.read_text(encoding="utf-8")
    marker = "\n  # --- A model in Ollama on this Mac."
    uncleared = ANOTHER.replace("    cleared: owner, 2026-10-31 (test)\n", "")
    _with(tmp_path, monkeypatch, text.replace(marker, uncleared + marker))
    try:
        with pytest.raises(services.ServicesError, match="cleared"):
            services.catalog()
    finally:
        services.catalog.cache_clear()


@pytest.mark.parametrize(
    "change, says",
    [
        ("url: https://api.blablador.fz-juelich.de/v1", "must be https"),
        ("unknown_thinking: model default", "unknown_thinking"),
        ("  - whisper\n", "keep whisper"),
        ("label: Blablador", "unknown field"),
    ],
)
def test_a_mistake_in_the_file_stops_with_its_name(tmp_path, monkeypatch, change, says):
    text = services.FILE.read_text(encoding="utf-8")
    broken = {
        "must be https": text.replace(
            change, "url: http://api.blablador.fz-juelich.de/v1"
        ),
        "unknown_thinking": text.replace(change, "unknown_thinking: sometimes", 1),
        "keep whisper": text.replace(change, ""),
        "unknown field": text.replace(change, "label: Blablador\n    colour: blue", 1),
    }[says]
    assert broken != text
    path = tmp_path / "services.yaml"
    path.write_text(broken, encoding="utf-8")
    monkeypatch.setattr(services, "FILE", path)
    services.catalog.cache_clear()
    try:
        with pytest.raises(services.ServicesError, match=says) as caught:
            services.catalog()
        assert str(path) in str(caught.value)
    finally:
        services.catalog.cache_clear()


def test_the_backend_chosen_at_setup(monkeypatch):
    monkeypatch.delenv("AUDIO_TO_INSIGHT_BACKEND", raising=False)
    assert services.default_backend() == "dkfz"
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "Blablador")
    assert services.default_backend() == "blablador"
    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "openai")
    with pytest.raises(services.ServicesError, match="dkfz, blablador, ollama"):
        services.default_backend()


def test_make_services_checks_a_service(blablador, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setitem(llm.BACKENDS, "blablador", blablador.api)
    monkeypatch.setattr(services, "translation_model", lambda name: ALIAS)
    assert services.main(["--check", "--only", "blablador"]) == 0
    out = capsys.readouterr().out
    assert "ok" in out and ALIAS in out and ROOT in out
    assert not blablador.asked  # no text sent


def test_a_model_the_service_dropped_fails(blablador, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setitem(llm.BACKENDS, "blablador", blablador.api)
    monkeypatch.setattr(services, "translation_model", lambda name: "alias-gone")
    assert services.main(["--check", "--only", "blablador"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "alias-gone" in out and "config/services.yaml" in out


def test_no_key_and_no_network_are_not_failures(monkeypatch, capsys):
    monkeypatch.delenv("DKFZ_API_KEY", raising=False)
    assert services.main(["--check", "--only", "dkfz"]) == 0
    assert "no DKFZ_API_KEY" in capsys.readouterr().out
    monkeypatch.setenv("BLABLADOR_API_KEY", "t")
    monkeypatch.setitem(llm.BACKENDS, "blablador", "https://127.0.0.1:9/v1")
    assert services.main(["--check", "--only", "blablador"]) == 0
    assert "warn  Blablador: not reachable" in capsys.readouterr().out


def test_make_doctor_and_make_services_use_it():
    doctor = (REPO / "scripts" / "doctor.sh").read_text()
    assert "-m audio_to_insight.services --check --brief" in doctor
    shared = (REPO / "scripts" / "runtime_env.sh").read_text()
    assert "audio_to_insight.services --check" in shared
    assert "services:" in (REPO / "Makefile").read_text()


def test_a_fully_local_mac_without_a_model_still_runs(tmp_path, monkeypatch):
    """Ollama chosen at setup but no model named yet: config.yaml loads
    (transcription goes on) and translation and coding say "not
    configured"; with the model named, both use it."""
    from test_ollama import TestInTheRun

    from audio_to_insight import translate_step
    from audio_to_insight.config import Config

    monkeypatch.setenv("AUDIO_TO_INSIGHT_BACKEND", "ollama")
    monkeypatch.delenv("AUDIO_TO_INSIGHT_LOCAL_MODEL", raising=False)
    tr = TestInTheRun()._load(tmp_path, monkeypatch, "")
    assert (tr.backend, tr.model) == ("ollama", "")
    assert "not configured" in translate_step.NO_LOCAL_MODEL
    monkeypatch.setenv("AUDIO_TO_INSIGHT_LOCAL_MODEL", "gemma4:e4b")
    config = Config.load(tmp_path / "c.yaml")
    assert config.translation.model == config.coding.model == "gemma4:e4b"
    assert config.coding.backend == "ollama"


def test_make_models_lists_what_a_service_offers(blablador, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setitem(llm.BACKENDS, "blablador", blablador.api)
    assert services.main(["--models", "--only", "blablador"]) == 0
    out = capsys.readouterr().out
    assert "Blablador: 1 model(s)" in out
    assert ALIAS in out and "usable" in out and f"behind it: {ROOT}" in out
    assert "131,072 tokens" in out and not blablador.asked


@pytest.mark.parametrize(
    "name, root, says",
    [
        ("dkfz/glm-5.3-flash", None, "in use: translation"),
        ("dkfz/text", None, "refused: an alias the service repoints"),
        ("zai-org/GLM-5.3-Flash", None, "refused: not a name the service accepts"),
        ("dkfz/gemma-4-31B", None, "refused: thinks, no known way"),
        ("dkfz/whisper-large-v3", None, "refused: speech recognition on a server"),
        ("dkfz/bge-reranker-v2-m3", None, "refused: not a chat model"),
        ("dkfz/Qwen3.8-flash-next", None, "usable"),
    ],
)
def test_what_the_pipeline_makes_of_each_dkfz_model(name, root, says):
    assert services.verdict("dkfz", name, root).startswith(says)


def test_blablador_aliases_by_the_model_behind_them():
    assert services.verdict("blablador", "alias-large", "Qwen/Qwen3.8") == "usable"
    assert "model's default" in services.verdict("blablador", "alias-huge", "MiniMax")
    assert services.verdict("blablador", "alias-embeddings").startswith("refused")


def test_a_local_model_needs_apple_silicon(tmp_path, monkeypatch):
    """Ollama on the Apple GPU (Metal): every Mac from M1 on; refused in
    config.yaml anywhere else, before a run starts (owner, 2026-10-31)."""
    from test_ollama import TestInTheRun

    from audio_to_insight import platforms
    from audio_to_insight.config import ConfigError

    monkeypatch.setattr(platforms, "apple_gpu", lambda: False)
    with pytest.raises(ConfigError, match="Apple Silicon"):
        TestInTheRun()._load(
            tmp_path, monkeypatch, "translation: {backend: ollama, model: m}\n"
        )


def test_make_services_live_sends_public_text_through_both_steps(monkeypatch, capsys):
    """make services LIVE=1: one translation window and one coding call on
    an invented exchange, each answer checked as a run checks it."""
    from standin_llm import StandIn

    stand = StandIn({"dkfz/glm-5.3-flash": None}, key="k")
    monkeypatch.setitem(llm.BACKENDS, "dkfz", stand.url + "/v1")
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    monkeypatch.delenv("BLABLADOR_API_KEY", raising=False)
    try:
        code = services.main(["--live", "--only", "dkfz", "--brief"])
    finally:
        stand.close()
    out = capsys.readouterr().out
    assert code == 0, out
    assert "translation with dkfz/glm-5.3-flash answered" in out
    assert "every line back and checked" in out
    assert "coding with dkfz/glm-5.3-flash answered" in out and "1 of 2 quote(s)" in out
    sent = " ".join(json.dumps(a) for a in stand.asked)
    assert all(t in sent for _, t in services.LIVE_LINES)  # only the public text


def test_a_live_answer_that_fails_the_checks_is_a_fail(monkeypatch, capsys):
    from standin_llm import StandIn

    stand = StandIn({"dkfz/glm-5.3-flash": None}, key="k")
    stand.answer = lambda messages: {"source_language": "de", "lines": []}  # lost
    monkeypatch.setitem(llm.BACKENDS, "dkfz", stand.url + "/v1")
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    try:
        code = services.main(["--live", "--only", "dkfz", "--brief"])
    finally:
        stand.close()
    assert code == 1 and "FAIL" in capsys.readouterr().out

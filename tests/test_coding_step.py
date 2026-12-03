"""AI coding in the run (coding_step; docs/design/AI-CODING.md, built
2026-10-31): on a real folder with the real rclone, stand-ins for the
translation API and the coding model.

Pins: translated transcripts (and corrected English ones) are coded, once
per model, prompt and mode; each coding is kept in Analysis/AI_Coding/
.results/ and a new .qdpx is written only when one was added, never over
an earlier one; Working_On, Translated and Recordings are never written by
coding; no model means "not configured"; a failure leaves a note, three wait
for a person; a used-up limit stops coding without blaming a file; the
marker's coding_context reaches the prompt; a dry run only says what it
would do; nothing of the text reaches the log or state/coding.jsonl."""

from __future__ import annotations

import json
import re
import zipfile

import pytest
from test_local_folder import RCLONE, run_once, tree
from test_translate import ENGLISH, Fake, _english
from test_translate_step import _reviewed

from audio_to_insight import coding_step, llm, nextcloud, pipeline, translate_step
from audio_to_insight.config import Config

pytestmark = pytest.mark.skipif(not RCLONE, reason="rclone is not installed")
pytest_plugins = ["test_local_folder"]

QUOTE = ENGLISH["عندي 3 أطفال"]  # "I have 3 children"


class Model:
    """Codes the line with the children as "Children"; invents one quote."""

    model = "coder-test"
    base_url = "http://127.0.0.1:11434"
    local = True

    def __init__(self):
        self.asked: list[tuple[str, str]] = []
        self.calls = 0
        self.seconds = 0.0
        self.prompt_tokens = self.completion_tokens = 0
        self.details = {"digest": "abc123def456"}
        self.fail = None

    def settings(self):
        return {"backend": "ollama", "model": self.model, "thinking": "off"}

    def chat_json(self, system, user, schema=None):
        if self.fail:
            raise self.fail
        self.calls += 1
        self.asked.append((system, user))
        if user.startswith("Below are candidate themes"):
            names = re.findall(r"^- ([^:]+):", user, re.MULTILINE)
            return {"codes": [{"name": "Family", "definition": "d", "merges": names}]}
        text = user.split("<<<\n", 1)[1]
        quote = QUOTE if QUOTE in text else "Hello, how are you?"
        return {
            "summary": "About children.",
            "themes": [
                {"name": "Children", "definition": "kids", "quotes": [quote]},
                {"name": "Made up", "definition": "x", "quotes": ["Nowhere said."]},
            ],
        }


@pytest.fixture
def coder(mac, tmp_path, monkeypatch):
    """The translation API and the coding model, stood in for; coding on."""
    fake = Fake(_english)
    monkeypatch.setenv("DKFZ_API_KEY", "key-from-itcf")
    monkeypatch.setattr(translate_step, "_backend", lambda config: fake)
    model = Model()
    monkeypatch.setattr(coding_step, "_client", lambda config: model)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "nextcloud: {remote: nc}\n"
        "coding: {backend: ollama, model: coder-test, reviewer: Jimmy}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AUDIO_TO_INSIGHT_CONFIG", str(cfg))
    return model


def _coding(study):
    return study / "Analysis" / "AI_Coding"


def _qdpx(study):
    return sorted(p.name for p in _coding(study).glob("*.qdpx"))


def test_a_run_codes_the_translation_and_writes_a_project(mac, coder, tmp_path):
    run_once()
    _reviewed(mac, tmp_path)
    before = tree(mac / "Recordings") | tree(mac / "Transcriptions" / "Working_On")
    run_once()  # translates, then codes
    results = list((_coding(mac) / ".results").glob("*.json"))
    assert [p.name for p in results] == [
        "REC001_transcript.coder-test.coding-1.chunks.json"
    ]
    kept = json.loads(results[0].read_text())
    assert (
        kept["source"] == "Transcriptions/Translated/REC001_transcript_TRANSLATED.docx"
    )
    assert len(kept["found"]) == 1 and len(kept["rejected"]) == 1  # invented: out
    (name,) = _qdpx(mac)
    with zipfile.ZipFile(_coding(mac) / name) as z:
        xml = z.read("project.qde").decode()
    assert xml.index("Jimmy") < xml.index("AI-coder-test")  # reviewer first
    assert "REC001_transcript" in xml
    # Coding writes only into Analysis/AI_Coding (and its notes).
    after = tree(mac / "Recordings") | tree(mac / "Transcriptions" / "Working_On")
    assert after == before
    assert not list((mac / "Processing").rglob("*.lock"))
    text = (mac / "Processing" / "RUN_REPORT.txt").read_text()
    assert "AI-coded in the last run" in text and name in text
    assert (_coding(mac) / "README.txt").is_file()


def test_coded_once_and_no_new_project_without_news(mac, coder, tmp_path):
    run_once()
    _reviewed(mac, tmp_path)
    run_once()
    calls = coder.calls
    run_once()
    assert coder.calls == calls and len(_qdpx(mac)) == 1


def test_without_a_model_it_is_not_configured(mac, coder, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("nextcloud: {remote: nc}\n", encoding="utf-8")
    run_once()
    _reviewed(mac, tmp_path)
    run_once()
    assert coder.calls == 0 and not _qdpx(mac)
    assert coding_step.NO_MODEL in (mac / "Processing" / "RUN_REPORT.txt").read_text()


def test_a_failure_leaves_a_note_then_waits_for_a_person(mac, coder, tmp_path):
    run_once()
    _reviewed(mac, tmp_path)
    coder.fail = llm.LLMError("no usable answer")
    for _ in range(4):
        run_once()  # never fails the run
    (note,) = (mac / "Processing" / "_coding").glob("*.failed.json")
    assert json.loads(note.read_text())["attempts"] == 3
    assert (
        "AI CODING NEEDS ATTENTION"
        in (mac / "Processing" / "RUN_REPORT.txt").read_text()
    )
    assert not _qdpx(mac)


def test_a_used_up_limit_blames_no_file(mac, coder, tmp_path):
    run_once()
    _reviewed(mac, tmp_path)
    coder.fail = llm.RateLimited("the server's usage limit is reached")
    run_once()
    assert not list((mac / "Processing").rglob("_coding/*.failed.json"))
    assert "usage limit" in (mac / "Processing" / "RUN_REPORT.txt").read_text()


def test_the_markers_study_context_reaches_the_prompt(mac, coder, tmp_path):
    (mac / "audio-to-insight.project").write_text(
        'coding_context: "access to care after migration"\n', encoding="utf-8"
    )
    run_once()
    _reviewed(mac, tmp_path)
    run_once()
    assert "access to care after migration" in coder.asked[0][0]


def test_an_english_transcript_is_coded_from_its_corrected_file(mac, coder, tmp_path):
    run_once()
    _reviewed(mac, tmp_path, language="en")
    run_once()  # translation: English, so none; coding: the corrected file
    (result,) = (_coding(mac) / ".results").glob("*.json")
    assert "Working_On" in json.loads(result.read_text())["source"]


def test_code_only_and_a_dry_run(mac, coder, tmp_path, caplog, monkeypatch):
    run_once()
    _reviewed(mac, tmp_path)
    assert pipeline.run_once(Config.load(), translate_only=True) == 0
    with caplog.at_level("INFO"):
        assert pipeline.run_once(Config.load(), dry_run=True, code_only=True) == 0
    assert "would code Translated/REC001_transcript_TRANSLATED.docx" in caplog.text
    assert coder.calls == 0
    monkeypatch.setattr(pipeline, "process_one", lambda *a, **k: pytest.fail("ran"))
    assert pipeline.run_once(Config.load(), code_only=True) == 0
    assert len(_qdpx(mac)) == 1


def test_nothing_of_the_text_reaches_the_log_or_the_rows(mac, coder, tmp_path, caplog):
    run_once()
    _reviewed(mac, tmp_path)
    with caplog.at_level("DEBUG"):
        run_once()
    rows = (Config.load().state_dir / "coding.jsonl").read_text()
    for text in (QUOTE, "Nowhere said", "children"):
        assert text not in caplog.text.replace("Children", "")
        assert text.lower() not in rows.lower()
    assert '"tool": "run"' in rows


def test_the_result_and_project_never_overwrite(mac, coder, tmp_path, monkeypatch):
    seen = []
    real = nextcloud.upload_file

    def upload(local, remote, *, overwrite):
        seen.append(overwrite)
        return real(local, remote, overwrite=overwrite)

    monkeypatch.setattr(nextcloud, "upload_file", upload)
    run_once()
    _reviewed(mac, tmp_path)
    seen.clear()
    run_once()
    assert seen and not any(seen)  # translation, coding and project: never over


class TestSettings:
    def _load(self, tmp_path, monkeypatch, text):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (tmp_path / "home" / "state").mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(tmp_path / "home"))
        cfg = tmp_path / "c.yaml"
        cfg.write_text("nextcloud: {remote: nc}\n" + text, encoding="utf-8")
        return Config.load(cfg).coding

    def test_no_default_model(self, tmp_path, monkeypatch):
        coding = self._load(tmp_path, monkeypatch, "")
        assert (coding.backend, coding.model, coding.mode) == ("dkfz", "", "chunks")

    @pytest.mark.parametrize(
        "text, says",
        [
            ("coding: {backend: openai}\n", "coding.backend"),
            ("coding: {mode: halves}\n", "coding.mode"),
            ("coding: {model: x, colour: red}\n", "unknown"),
            ("coding: {backend: ollama, model: 'x:cloud'}\n", "leave this Mac"),
            ("coding: {model: dkfz/gemma-4-31B}\n", "no known way"),
        ],
    )
    def test_what_is_refused(self, tmp_path, monkeypatch, text, says):
        from audio_to_insight.config import ConfigError

        with pytest.raises(ConfigError, match=says):
            self._load(tmp_path, monkeypatch, text)

    def test_the_vm_has_no_ollama(self, tmp_path, monkeypatch):
        from audio_to_insight.config import ConfigError

        monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "docker-linux")
        with pytest.raises(ConfigError, match="no Ollama"):
            self._load(tmp_path, monkeypatch, "coding: {backend: ollama, model: m}\n")


def test_the_marker_takes_one_line_of_context():
    from audio_to_insight.config import ConfigError, parse_marker

    assert parse_marker("# only comments\n", "m") == {}
    assert parse_marker('coding_context: "a  study\n of care"\n', "m") == {
        "coding_context": "a study of care"
    }
    with pytest.raises(ConfigError, match="one line of text"):
        parse_marker("coding_context: [a, b]\n", "m")
    with pytest.raises(ConfigError, match="unknown"):
        parse_marker("colour: red\n", "m")

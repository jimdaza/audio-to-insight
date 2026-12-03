"""The coding evaluation (analysis.coding_eval; owner, 2026-10-30): models by
mode by language, on reviewed interviews and their translations, against a
stand-in model (no network).

Pins: an interview and its translation are paired, an English one is coded
once and left out of the language comparison, a missing translation is
refused; every quote is located (Arabic marks ignored) or rejected and
counted; theme names in English for both languages; runs compared line by
line through the shared timestamps; every answer is kept, so a stopped run
goes on without paying twice; thinking off; the record holds numbers, the
quotes stay in the local folder."""

from __future__ import annotations

import csv
import json
import re
import zipfile

import pytest
from test_translate import ARABIC, _transcript

from analysis import coding, coding_eval, prompts, quotes
from audio_to_insight import llm
from audio_to_insight.llm import RateLimited

ENGLISH = [
    ("SPEAKER_00", 1, 4, "Hello, how are you today?"),
    ("SPEAKER_01", 5, 9, "Thank God, [ID3] is fine and well"),
    ("SPEAKER_01", 9, 12, "I have 3 children at home now"),
    ("SPEAKER_00", 13, 15, "[laughs]"),
]
INVENTED = "This sentence is nowhere in the interview."


class Model:
    """Codes the third timed line as "Children", always; invents one quote."""

    def __init__(self, model="dkfz/glm-5.3-flash", limit_after=None):
        self.model = model
        self.base_url = "https://llm-api.aic.dkfz.de/v1"
        self.calls = 0
        self.seconds = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.asked: list[tuple[str, str, dict | None]] = []
        self.limit_after = limit_after

    def chat_json(self, system, user, schema=None):
        if self.limit_after is not None and self.calls >= self.limit_after:
            raise RateLimited("the server's usage limit is reached")
        self.calls += 1
        self.seconds += 2.0
        self.prompt_tokens += 100
        self.completion_tokens += 10
        self.asked.append((system, user, schema))
        if user.startswith("Below are candidate themes"):
            names = re.findall(r"^- ([^:]+):", user, re.MULTILINE)
            return {"codes": [{"name": "Family", "definition": "d", "merges": names}]}
        text = user.split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]
        timed = [line for line in text.splitlines() if line.startswith("[")]
        said = timed[2].split("] ", 1)[1] if len(timed) > 2 else timed[0]
        return {
            "summary": "About children.",
            "themes": [
                {"name": "Children", "definition": "kids", "quotes": [said]},
                {"name": "Made up", "definition": "x", "quotes": [INVENTED]},
            ],
        }


@pytest.fixture
def folder(tmp_path):
    """Two Arabic interviews with their translations, and one English one."""
    (tmp_path / "en").mkdir()
    for name in ("ID1_REC001_transcript", "ID2_REC001_transcript"):
        _transcript(tmp_path, ARABIC, name=name)
        english = _transcript(tmp_path / "en", ENGLISH, language="en", name=name)
        english.rename(tmp_path / f"{name}_TRANSLATED.docx")
    _transcript(tmp_path, ENGLISH, language="en", name="ID3_REC001_transcript")
    return tmp_path


def _evaluate(folder, models=("dkfz/glm-5.3-flash",), **kw):
    made = {}

    def client_for(model):
        made[model] = made.get(model) or Model(model, kw.pop("limit_after", None))
        return made[model]

    record = coding_eval.evaluate(
        folder,
        list(models),
        folder / "coding-eval",
        context="barriers to care",
        reviewer="Jimmy",
        client_for=client_for,
    )
    return record, made


def test_interviews_are_paired_with_their_translations(folder):
    found = coding_eval.interviews(folder)
    names = [(n, o.code, e is not None) for n, o, e in found]
    assert names == [
        ("ID1_REC001_transcript", "ar", True),
        ("ID2_REC001_transcript", "ar", True),
        ("ID3_REC001_transcript", "en", False),  # coded once, from itself
    ]
    original, english = found[0][1], found[0][2]
    assert [k for k in original.keys if k] == [k for k in english.keys if k]


def test_a_missing_translation_is_refused(folder):
    (folder / "ID2_REC001_transcript_TRANSLATED.docx").unlink()
    with pytest.raises(coding_eval.EvalError, match="no translation"):
        coding_eval.interviews(folder)


def test_every_model_mode_and_language(folder):
    _, made = _evaluate(
        folder, models=("dkfz/glm-5.3-flash", "dkfz/Qwen3.8-flash-next")
    )
    out = folder / "coding-eval"
    rows = list(csv.DictReader((out / "coding-eval.csv").open()))
    assert {(r["model"], r["mode"], r["language"]) for r in rows} == {
        (m, mode, lang)
        for m in ("dkfz/glm-5.3-flash", "dkfz/Qwen3.8-flash-next")
        for mode in coding_eval.MODES
        for lang in coding_eval.LANGUAGES
    }
    for r in rows:
        assert r["codes"] == "1"  # merged into one English code
        assert r["quotes_rejected"] == "3"  # the invented quote, per interview
        assert float(r["rejected_share"]) == 0.5
    assert sorted(p.name for p in out.glob("*.qdpx")) == [
        "dkfz_Qwen3.8-flash-next.chunks.qdpx",
        "dkfz_Qwen3.8-flash-next.whole.qdpx",
        "dkfz_glm-5.3-flash.chunks.qdpx",
        "dkfz_glm-5.3-flash.whole.qdpx",
    ]
    # Theme names in English for both languages; quotes in the transcript's.
    system, _user, schema = made["dkfz/glm-5.3-flash"].asked[0]
    assert "transcript in Arabic" in system and "barriers to care" in system
    assert "in English" in system and schema == prompts.SCHEMA


def test_the_two_languages_are_compared_line_by_line(folder):
    record, _ = _evaluate(folder)
    pairs = {(p["run_a"], p["run_b"]): p for p in record["agreement"]}
    lang = pairs[
        (
            "dkfz/glm-5.3-flash | whole | original",
            "dkfz/glm-5.3-flash | whole | english",
        )
    ]
    # The same line coded in both versions: full agreement, on the two
    # translated interviews only (the English one would agree with itself).
    assert lang["interviews"] == 2
    assert lang["lines_jaccard"] == 1.0 and lang["themes_best_match"] == 1.0
    assert lang["lines_kappa"] == 1.0
    # Modes compared within a language, on every interview.
    modes = pairs[
        (
            "dkfz/glm-5.3-flash | whole | original",
            "dkfz/glm-5.3-flash | chunks | original",
        )
    ]
    assert modes["interviews"] == 3


def test_a_second_run_pays_nothing(folder):
    _, first = _evaluate(folder)
    assert first["dkfz/glm-5.3-flash"].calls > 0
    record, second = _evaluate(folder)
    assert second["dkfz/glm-5.3-flash"].calls == 0
    assert all(int(r["answers_reused"]) > 0 for r in record["runs"])


def test_a_used_up_limit_stops_and_the_next_run_goes_on(folder):
    record, _ = _evaluate(folder, limit_after=2)
    assert record["stopped"] and "usage limit" in record["stopped"]
    kept = len(list((folder / "coding-eval" / ".results").glob("*.json")))
    assert kept == 2
    record, _ = _evaluate(folder)
    assert not record["stopped"]
    assert len(record["runs"]) == len(coding_eval.MODES) * 2


def test_the_record_holds_numbers_the_quotes_stay_local(folder, tmp_path):
    _evaluate(folder)
    from audio_to_insight.config import home_dir

    rows = (home_dir() / "state" / "coding.jsonl").read_text()
    assert INVENTED not in rows and "children" not in rows.lower()
    assert '"prompt_version": "coding-1"' in rows
    rejected = json.loads((folder / "coding-eval" / "rejected-quotes.json").read_text())
    assert any(INVENTED in q["quote"] for qs in rejected.values() for q in qs)


def test_the_qdpx_holds_both_versions_and_the_reviewer_first(folder):
    _evaluate(folder)
    path = folder / "coding-eval" / "dkfz_glm-5.3-flash.whole.qdpx"
    with zipfile.ZipFile(path) as z:
        xml = z.read("project.qde").decode("utf-8")
    assert "ID1_REC001_transcript (original, ar)" in xml
    assert "ID1_REC001_transcript (English)" in xml
    assert xml.index("Jimmy") < xml.index("AI-dkfz/glm-5.3-flash-whole")


def test_the_models_are_asked_through_the_one_client(monkeypatch):
    """Thinking off as for translation, the model checked before any text
    is sent (coding.client_for, the run's too)."""
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    checked = []
    monkeypatch.setattr(
        llm.Client, "check_model", lambda self: checked.append(self.model) or []
    )
    client = coding_eval.dkfz_client("dkfz/glm-5.3-flash")
    assert isinstance(client, llm.Client) and checked == ["dkfz/glm-5.3-flash"]
    assert client.extra == {"reasoning_effort": "low"}
    with pytest.raises(llm.LLMError, match="no known way"):
        coding_eval.dkfz_client("dkfz/gemma-4-31B")
    with pytest.raises(llm.CloudNotAllowed):  # a remote service only when allowed
        coding.client_for("dkfz/glm-5.3-flash", "dkfz")


def test_kappa_and_jaccard():
    universe = {1, 2, 3, 4}
    assert coding_eval._kappa({1, 2}, {1, 2}, universe) == 1.0
    assert coding_eval._kappa({1, 2}, {3, 4}, universe) == -1.0
    assert coding_eval._jaccard({1, 2}, {2, 3}) == round(1 / 3, 3)
    assert coding_eval._jaccard(set(), set()) is None


@pytest.mark.parametrize(
    "quote, text",
    [
        ("ذهبت الى المستشفى مع امي", "قالت: ذَهَبْتُ إلى المستشفـى مع أمي اليوم"),
        ("ميخواهم به خانه بروم", "گفت: می‌خواهم به خانه بروم"),
    ],
)
def test_arabic_and_persian_spellings_are_found(quote, text):
    assert quotes.locate(quote, text) is not None


def test_another_word_is_still_rejected():
    assert quotes.locate("ذهبت الى البيت مع امي", "ذَهَبْتُ إلى المستشفـى مع أمي") is None

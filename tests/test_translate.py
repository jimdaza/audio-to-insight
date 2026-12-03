"""Translation of reviewed transcripts (docs/design/TRANSLATION.md, step 1).

The source is a transcript made by the pipeline's own DOCX writer, the
model a stand-in: no network in these tests.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from docx import Document

from audio_to_insight import docx_export, llm, translate
from audio_to_insight.score import read_lines

ARABIC = [
    ("SPEAKER_00", 1, 4, "مرحبا، كيف حالك؟"),
    ("SPEAKER_01", 5, 9, "الحمد لله، [ID3] بخير"),
    ("SPEAKER_01", 9, 12, "عندي 3 أطفال"),
    ("SPEAKER_00", 13, 15, "[laughs]"),
]


def _transcript(tmp_path: Path, segments, language="ar", name="REC001_transcript"):
    data = {
        "language": language,
        "segments": [
            {"speaker": s, "start": a, "end": b, "text": t} for s, a, b, t in segments
        ],
    }
    src = tmp_path / "rec.json"
    src.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / f"{name}_CORRECTED.docx"
    docx_export.write(src, out, provenance={"model": "m"})
    return out


class Fake:
    """A stand-in model: English for every line, as told."""

    name = "fake"
    model = "fake-model"

    def __init__(self, answer=None, language="ar"):
        self.calls: list[tuple[list[str], list[str]]] = []
        self.answer = answer or (lambda text: f"EN({text})")
        self.language = language

    def translate(self, language, context, lines):
        self.calls.append((list(context), list(lines)))
        return self.language, [self.answer(t) for t in lines]


ENGLISH = {
    "مرحبا، كيف حالك؟": "Hello, how are you?",
    "الحمد لله، [ID3] بخير": "Thank God, [ID3] is fine",
    "عندي 3 أطفال": "I have 3 children",
    "[laughs]": "[laughs]",
}


def _english(text):
    return ENGLISH.get(text, f"EN {text}")


def test_every_line_keeps_its_timestamp_and_speaker(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    out, result = translate.translate_file(src, backend=Fake(_english))
    assert out.name == "REC001_transcript_TRANSLATED.docx"
    assert sum(result.flagged.values()) == 0
    before = read_lines(src)
    after = read_lines(out)
    assert [t for t, _ in after] == [t for t, _ in before]  # same times, same order
    assert [text for _, text in after] == list(ENGLISH.values())
    paragraphs = [p.text for p in Document(str(out)).paragraphs]
    assert "SPEAKER_00" in paragraphs and "SPEAKER_01" in paragraphs
    assert "[00:00:05 - 00:00:09] Thank God, [ID3] is fine" in paragraphs
    # Left to right: no direction marks are carried over from the Arabic.
    assert not any("‎" in p for p in paragraphs)


def test_the_header_names_source_model_and_prompt(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    out, result = translate.translate_file(src, backend=Fake(_english))
    text = "\n".join(p.text for p in Document(str(out)).paragraphs)
    assert result.source.sha1 in text
    assert f"prompt {translate.PROMPT_VERSION}" in text
    assert "Source language: ar" in text
    props = json.loads(Document(str(out)).core_properties.comments)
    assert props["source_sha1"] == result.source.sha1
    assert props["model"] == "fake-model"


def test_windows_carry_context_and_never_translate_it_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(translate, "WINDOW", 2)
    monkeypatch.setattr(translate, "CONTEXT", 1)
    src = _transcript(tmp_path, ARABIC)
    fake = Fake(_english)
    translate.translate_file(src, backend=fake)
    texts = [t for *_, t in ARABIC]
    assert fake.calls == [([], texts[0:2]), ([texts[1]], texts[2:4])]


def test_only_a_reviewed_file_is_translated(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    plain = src.with_name("REC001_transcript.docx")
    src.rename(plain)
    with pytest.raises(translate.TranslationError, match="CORRECTED"):
        translate.translate_file(plain, backend=Fake())


def test_an_existing_translation_is_never_overwritten(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    existing = tmp_path / "REC001_transcript_TRANSLATED.docx"
    existing.write_bytes(b"theirs")
    with pytest.raises(translate.TranslationError, match="never overwritten"):
        translate.translate_file(src, backend=Fake())
    assert existing.read_bytes() == b"theirs"


def test_an_english_source_is_skipped(tmp_path):
    src = _transcript(tmp_path, [("SPEAKER_00", 1, 2, "Hello there")], language="en")
    fake = Fake()
    out, result = translate.translate_file(src, backend=fake)
    assert out is None and result.english and not fake.calls
    assert not (tmp_path / "REC001_transcript_TRANSLATED.docx").exists()


def test_an_unknown_language_is_named_by_the_model(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    doc = Document(str(src))  # a reviewer removed the header
    for p in doc.paragraphs:
        if p.text.startswith("Language detected"):
            p._p.getparent().remove(p._p)
    doc.save(str(src))
    out, result = translate.translate_file(src, backend=Fake(_english))
    assert out and result.language == "ar"
    english = Fake(language="en")
    src2 = _transcript(tmp_path, [("SPEAKER_00", 1, 2, "Hello")], name="B")
    doc = Document(str(src2))
    for p in doc.paragraphs:
        if p.text.startswith("Language detected"):
            p._p.getparent().remove(p._p)
    doc.save(str(src2))
    out2, result2 = translate.translate_file(src2, backend=english)
    assert out2 is None and result2.english


def test_a_lost_line_is_retried_in_halves_then_flagged(tmp_path):
    src = _transcript(tmp_path, ARABIC)

    class Drops(Fake):
        def translate(self, language, context, lines):
            self.calls.append((list(context), list(lines)))
            return "ar", [None if "أطفال" in t else _english(t) for t in lines]

    fake = Drops()
    out, result = translate.translate_file(src, backend=fake)
    assert len(fake.calls) == 3  # the window, then its two halves
    assert result.retries == 1 and result.flagged == {"missing": 1}
    paragraphs = [p.text for p in Document(str(out)).paragraphs]
    assert any(
        "[TRANSLATION CHECK: missing] [TRANSLATION MISSING]" in p for p in paragraphs
    )
    assert "[00:00:01 - 00:00:04] Hello, how are you?" in paragraphs  # others kept


def test_a_retry_that_succeeds_leaves_no_flag(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    state = {"first": True}

    class Flaky(Fake):
        def translate(self, language, context, lines):
            self.calls.append((list(context), list(lines)))
            if state.pop("first", False):
                return "ar", [None] * len(lines)
            return "ar", [_english(t) for t in lines]

    _, result = translate.translate_file(src, backend=Flaky())
    assert result.retries == 1 and not result.flagged


@pytest.mark.parametrize(
    "source, translation, problem",
    [
        ("الحمد لله، [ID3] بخير", "Thank God, he is fine", "bracket changed"),
        ("عندي 3 أطفال", "I have three children", None),  # spelled out
        ("МРТ 3 месяца назад", "MRI three months ago", None),
        ("21-го", "on the twenty-first", "number missing"),  # ordinals: not
        ("Я сделала 21-го", "I did it on the 21st", None),
        ("9 yil önce", "Nine years ago", None),
        ("1 sene 2 ay falan oldu.", "It's been about a year and two months.", None),
        ("1,5 sene oldu.", "It's been a year and a half.", None),
        ("1-2 saat kriz gelmez", "the seizure won't come for an hour or two", None),
        ("1,5 sene oldu.", "It's been a year.", "number missing"),
        ("عندي 3 أطفال", "I have four children", "number missing"),
        ("عندي 3 أطفال", "I have children", "number missing"),
        ("عندي ٣ أطفال", "I have 3 children", None),  # Arabic-Indic digits
        ("مرحبا كيف حالك", "مرحبا كيف حالك", "untranslated"),
        ("Okay, okay", "Okay, okay", None),  # already English: stays
        ("هذا سطر طويل بما يكفي للفحص", "Yes", "length"),
        # Chinese and Korean: a character carries about a word, so a correct
        # English line runs several times longer (found 2026-12-03).
        (
            "我今天去医院看了医生，他说我的血压有点高。",
            (
                "Today I went to the hospital to see a doctor, and he said my "
                "blood pressure is a bit high."
            ),
            None,
        ),
        (
            "오늘 병원에 가서 의사를 만났어요.",
            "Today I went to the hospital and saw a doctor.",
            None,
        ),
        ("我很担心我的孩子们的未来，因为现在找工作太难了。", "I am worried.", "length"),
        ("مرحبا", "", "missing"),
        ("[inaudible]", "[inaudible]", None),
        # Notes the prompt forbids are caught; the allowed ones are not.
        ("Bunu bilmiyorum", "I don't know that [sic]", "note added"),
        ("Gerisi yok bende", "The rest is not in me [I don't remember]", "note added"),
        ("Halam geldi", "My aunt [hala] came", None),
        ("Bir şey dedi", "He said something [?]", None),
        ("Il a dit bonjour", "[from French: He said hello]", None),
        ("[both laugh] evet", "[both laugh] yes", None),  # the reviewer's own
    ],
)
def test_checks(source, translation, problem):
    assert translate.check_line(source, translation) == problem


def test_a_reviewers_layout_is_read(tmp_path):
    """Renamed speakers, Word's arrow between the times, a line break inside
    a paragraph and a note without a time: all kept, in order."""
    doc = Document()
    doc.add_paragraph("Language detected: ar")
    label = doc.add_paragraph()
    label.add_run("Interviewer").bold = True
    doc.add_paragraph("[00:00:01 \u2192 00:00:04] مرحبا")
    doc.add_paragraph("[00:00:05 - 00:00:06] نعم\n[00:00:07 - 00:00:08] لا")
    doc.add_paragraph("ملاحظة بدون وقت")
    path = tmp_path / "X_CORRECTED.docx"
    doc.save(str(path))
    source = translate.read_source(path)
    assert [(u.kind, u.prefix) for u in source.units] == [
        ("speaker", ""),
        ("line", "[00:00:01 \u2192 00:00:04]"),
        ("line", "[00:00:05 - 00:00:06]"),
        ("line", "[00:00:07 - 00:00:08]"),
        ("text", ""),
    ]
    assert source.language == "ar"
    out, _ = translate.translate_file(path, backend=Fake())
    paragraphs = [p.text for p in Document(str(out)).paragraphs]
    assert "Interviewer" in paragraphs
    assert "[00:00:01 \u2192 00:00:04] EN(مرحبا)" in paragraphs
    assert "EN(ملاحظة بدون وقت)" in paragraphs


def test_a_failing_api_writes_nothing(tmp_path):
    src = _transcript(tmp_path, ARABIC)

    class Down(Fake):
        def translate(self, language, context, lines):
            raise translate.TranslationError("DKFZ API: cannot reach it")

    with pytest.raises(translate.TranslationError):
        translate.translate_file(src, backend=Down())
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "REC001_transcript_CORRECTED.docx",
        "rec.json",
    ]


def test_the_row_holds_numbers_and_names_only(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    _, result = translate.translate_file(src, backend=Fake(_english))
    row = json.dumps(result.row(), ensure_ascii=False)
    for _, _, _, text in ARABIC:
        if text != "[laughs]":
            assert text not in row
    assert result.row()["lines"] == 4


# -- the DKFZ backend ---------------------------------------------------------------


def _dkfz(monkeypatch, answers, models=(translate.DKFZ_MODEL,)):
    monkeypatch.setenv("DKFZ_API_KEY", "secret-key")
    sent = []

    def fake_post(self, url, payload):
        sent.append((url, payload))
        if payload is None:
            return {"data": [{"id": m} for m in models]}
        return {"choices": [{"message": {"content": json.dumps(answers.pop(0))}}]}

    monkeypatch.setattr(llm.Client, "_post", fake_post)
    return translate.DKFZ(), sent


def test_dkfz_sends_the_exact_model_and_a_schema(tmp_path, monkeypatch):
    src = _transcript(tmp_path, ARABIC)
    english = list(ENGLISH.values())
    backend, sent = _dkfz(
        monkeypatch,
        [
            {
                "source_language": "ar",
                "lines": [{"id": i, "text": t} for i, t in enumerate(english)],
            }
        ],
    )
    out, _ = translate.translate_file(src, backend=backend)
    assert [t for _, t in read_lines(out)] == english
    url, payload = sent[1]
    assert url == "https://llm-api.aic.dkfz.de/v1/chat/completions"
    assert payload["model"] == translate.DKFZ_MODEL
    assert payload["temperature"] == 0
    assert payload["response_format"]["type"] == "json_schema"
    assert "secret-key" not in json.dumps(payload)
    header = "\n".join(p.text for p in Document(str(out)).paragraphs)
    assert "DKFZ API (llm-api.aic.dkfz.de)" in header


def test_dkfz_ids_are_matched_not_trusted(monkeypatch):
    backend, _ = _dkfz(
        monkeypatch,
        [
            {
                "source_language": "ar",
                "lines": [
                    {"id": 2, "text": "second"},
                    {"id": 1, "text": "first"},
                    {"id": 1, "text": "first again"},
                    {"id": 9, "text": "invented"},
                ],
            }
        ],
    )
    # Context ids 0; lines 1 and 2.
    language, out = backend.translate("ar", ["ctx"], ["a", "b"])
    assert language == "ar"
    assert out == [None, "second"]  # id 1 came twice: not trusted


def test_dkfz_refuses_a_retired_model(tmp_path, monkeypatch):
    src = _transcript(tmp_path, ARABIC)
    backend, _ = _dkfz(monkeypatch, [], models=("dkfz/text",))
    with pytest.raises(translate.TranslationError, match="does not offer"):
        translate.translate_file(src, backend=backend)


def test_dkfz_needs_its_key(monkeypatch):
    monkeypatch.delenv("DKFZ_API_KEY", raising=False)
    with pytest.raises(translate.TranslationError, match="DKFZ_API_KEY"):
        translate.DKFZ()


def test_a_remote_service_needs_allow_cloud(monkeypatch):
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    with pytest.raises(llm.CloudNotAllowed):
        llm.Client(model="dkfz/glm-test", backend="dkfz")


def test_nothing_of_the_text_is_logged(tmp_path, caplog):
    src = _transcript(tmp_path, ARABIC)
    with caplog.at_level("DEBUG"):
        translate.translate_file(src, backend=Fake(_english))
    for _, _, _, text in ARABIC:
        if text != "[laughs]":
            assert text not in caplog.text
    for english in ENGLISH.values():
        if english != "[laughs]":
            assert english not in caplog.text


def test_a_wrong_name_says_what_is_there(tmp_path):
    _transcript(tmp_path, ARABIC)
    with pytest.raises(translate.TranslationError) as err:
        translate.translate_file(
            tmp_path / "REC999_transcript_CORRECTED.docx", backend=Fake()
        )
    assert "not found" in str(err.value)
    assert "REC001_transcript_CORRECTED.docx" in str(err.value)  # what is there


def test_a_file_that_is_not_a_docx_says_so(tmp_path):
    bad = tmp_path / "REC002_transcript_CORRECTED.docx"
    bad.write_bytes(b"not a word file")
    with pytest.raises(translate.TranslationError, match="Word .docx"):
        translate.translate_file(bad, backend=Fake())


def test_progress_is_shown_per_window(tmp_path, caplog):
    """One window can take minutes: the terminal must show it is working."""
    src = _transcript(tmp_path, ARABIC)
    with caplog.at_level("INFO"):
        translate.translate_file(src, backend=Fake(_english))
    assert "1 windows of 40" in caplog.text
    assert "window 1 of 1 (lines 1-4) ..." in caplog.text
    assert "window 1 of 1 done in" in caplog.text


def test_a_timeout_says_so_and_names_the_network(monkeypatch):
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    backend = translate.DKFZ()

    def slow(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm.urllib.request, "urlopen", slow)
    with pytest.raises(translate.TranslationError) as caught:
        backend.check_model()
    message = str(caught.value)
    assert "timed out: no answer from" in message
    assert "inside DKFZ's network" in message


class Stuck(Fake):
    """Hangs (raises) on the first call for a window, then answers."""

    def __init__(self, fail_calls):
        super().__init__(_english)
        self.fail_calls = set(fail_calls)
        self.n = 0

    def translate(self, language, context, lines):
        self.n += 1
        if self.n in self.fail_calls:
            # As Model.translate raises it: wrapped, from the client's error.
            cause = llm.TimedOut("timed out: no answer from x (waited up to 300 s)")
            raise translate.TranslationError(f"DKFZ API: {cause}") from cause
        return super().translate(language, context, lines)


def test_a_stuck_window_is_tried_again_in_halves(tmp_path, caplog):
    """Qwen 3.6 once hung on one window and the whole file was lost."""
    src = _transcript(tmp_path, ARABIC)
    backend = Stuck({1})
    with caplog.at_level("INFO"):
        path, result = translate.translate_file(src, backend=backend)
    assert path.exists() and result.row()["flagged_lines"] == 0
    assert result.retries == 1 and backend.n == 3
    assert "no answer within 300 s; trying again in halves" in caplog.text


def test_a_window_that_fails_again_stops_the_file(tmp_path):
    src = _transcript(tmp_path, ARABIC)
    with pytest.raises(translate.TranslationError, match="timed out"):
        translate.translate_file(src, backend=Stuck({1, 2}))
    assert not list(tmp_path.glob("*_TRANSLATED.docx"))


def test_a_cut_off_answer_is_refused(monkeypatch):
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    sent = {}

    def post(url, payload):
        sent.update(payload)
        return {"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}

    client = llm.Client(model="dkfz/glm-test", backend="dkfz", allow_cloud=True)
    monkeypatch.setattr(client, "_post", post)
    with pytest.raises(llm.LLMError, match="cut off"):
        client.chat_json("s", "u", {"type": "object"}, max_tokens=123)
    assert sent["max_tokens"] == 123
    assert translate.DKFZ().client.timeout == translate.WINDOW_TIMEOUT


def test_translation_sends_no_answer_cap(monkeypatch):
    """A cap counts a reasoning model's thinking and cut off every window of
    Qwen and GLM (2026-10-28)."""
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    backend = translate.DKFZ()
    sent = {}

    def chat(system, user, schema=None, max_tokens=None, extra=None):
        sent["max_tokens"] = max_tokens
        return {"source_language": "tr", "lines": [{"id": 0, "text": "Hello"}]}

    monkeypatch.setattr(backend.client, "chat_json", chat)
    backend.translate("tr", [], ["Merhaba"])
    assert sent["max_tokens"] is None


@pytest.mark.parametrize(
    "model, fields",
    [
        ("dkfz/Qwen3.8-27B", {"chat_template_kwargs": {"enable_thinking": False}}),
        (
            "dkfz/Qwen3.8-flash-next",
            {"chat_template_kwargs": {"enable_thinking": False}},
        ),
        ("dkfz/glm-5.3-flash", {"reasoning_effort": "low"}),
    ],
)
def test_thinking_off_sends_the_switch_that_worked(
    monkeypatch, tmp_path, model, fields
):
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    backend = translate.DKFZ(model=model)  # off by default
    sent = {}

    def post(url, payload):
        sent["payload"] = payload
        user = payload["messages"][1]["content"]
        ids = [e["id"] for e in json.loads(user)["lines"]]
        answer = {
            "source_language": "ar",
            "lines": [{"id": i, "text": f"EN {i}"} for i in ids],
        }
        return {"choices": [{"message": {"content": json.dumps(answer)}}]}

    monkeypatch.setattr(backend.client, "_post", post)
    monkeypatch.setattr(backend, "check_model", lambda: [model])
    src = _transcript(tmp_path, ARABIC)
    path, result = translate.translate_file(src, backend=backend)
    assert {k: sent["payload"][k] for k in fields} == fields
    assert result.row()["thinking"] == "off"
    header = [p.text for p in Document(str(path)).paragraphs][:8]
    assert any("thinking off" in line for line in header)


def test_thinking_is_off_unless_asked_and_unknown_models_are_refused(monkeypatch):
    """Owner, 2026-10-28: thinking off for translation unless asked."""
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    assert translate.DKFZ(model="dkfz/Qwen3.8-27B", thinking=True).extra == {}
    # The default, GLM, by DKFZ's fixed name, gets its own switch. Gemma 4
    # has none left: its name without thinking is switched off (11.11.26).
    assert translate.DKFZ_MODEL == "dkfz/glm-5.3-flash"
    assert translate.DKFZ().extra == {"reasoning_effort": "low"}
    with pytest.raises(translate.TranslationError, match="no known way"):
        translate.DKFZ(model="dkfz/gemma-4-31B")  # thinks, no known switch
    assert translate.DKFZ(model="dkfz/gemma-4-31B", thinking=True).extra == {}


def test_a_used_up_quota_stops_at_once_and_hides_the_key(monkeypatch, tmp_path):
    """DKFZ's 500,000-token limit ran out mid-loop (2026-10-28): no retry
    into it, the reset time shown, the key's hash not printed."""
    import io
    import urllib.error

    monkeypatch.setenv("DKFZ_API_KEY", "k")
    later = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    body = (
        '{"error":{"message":"Rate limit exceeded for api_key: abc123secret. '
        "Limit type: tokens. Current limit: 500000, Remaining: 0. Limit resets "
        f'at: {later}","code":"429"}}}}'
    )
    calls = []

    def refuse(request, timeout):
        calls.append(request.full_url)
        if request.full_url.endswith("/models"):
            return io.BytesIO(
                json.dumps({"data": [{"id": translate.DKFZ_MODEL}]}).encode()
            )
        raise urllib.error.HTTPError(
            request.full_url, 429, "Too Many", {}, io.BytesIO(body.encode())
        )

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(request, timeout):
        out = refuse(request, timeout)
        return Response(out.getvalue())

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    src = _transcript(tmp_path, ARABIC)
    with pytest.raises(translate.QuotaReached) as caught:
        translate.translate_file(src)
    message = str(caught.value)
    assert "500000 tokens" in message and later in message
    assert "abc123secret" not in message
    assert sum(u.endswith("/chat/completions") for u in calls) == 1  # no halves


def test_tokens_are_counted_and_recorded(monkeypatch, tmp_path):
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    backend = translate.DKFZ()

    def post(url, payload):
        ids = [e["id"] for e in json.loads(payload["messages"][1]["content"])["lines"]]
        content = json.dumps(
            {
                "source_language": "ar",
                "lines": [{"id": i, "text": f"EN {i}"} for i in ids],
            }
        )
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
        }

    monkeypatch.setattr(backend.client, "_post", post)
    monkeypatch.setattr(backend, "check_model", lambda: [backend.model])
    _, result = translate.translate_file(_transcript(tmp_path, ARABIC), backend=backend)
    row = result.row()
    # Every call counted, the retries in halves too.
    assert (row["tokens_in"], row["tokens_out"]) == (
        100 * row["calls"],
        40 * row["calls"],
    )


def test_a_retyped_speaker_label_in_any_case_stays_a_label(tmp_path):
    doc = Document()
    for text in (
        "speaker_01",
        "[00:00:01 - 00:00:02] مرحبا",
        "Speaker_00",
        "[00:00:03 - 00:00:04] نعم",
    ):
        doc.add_paragraph(text)
    path = tmp_path / "REC_CORRECTED.docx"
    doc.save(str(path))
    source = translate.read_source(path)
    assert [u.text for u in source.to_translate] == ["مرحبا", "نعم"]


def test_the_trial_prompt_is_chosen_per_run_and_recorded(monkeypatch, tmp_path):
    """translate-3 (smoother English) beside translate-2; translate-4 is
    translate-3 plus the rule against repairing garbled text."""
    monkeypatch.setenv("DKFZ_API_KEY", "k")
    assert translate.PROMPT_VERSION == "translate-4"
    four = translate.PROMPTS["translate-4"]
    assert (
        "Never\n  repair them" in four
        and "Never\n  repair them" not in translate.PROMPTS["translate-3"]
    )
    assert four.replace(translate._GARBLED, "") == translate.PROMPTS["translate-3"]
    three = translate.PROMPTS["translate-3"]
    # The faithfulness rules and notes are the same; only readability changes.
    for rule in ("Do not interpret.", "Never guess silently.", "no [sic]"):
        assert rule in three and rule in translate.PROMPTS["translate-2"]
    assert "Fillers that carry no meaning" in three
    backend = translate.DKFZ(prompt="translate-3")
    sent = {}

    def chat(system, user, schema=None, max_tokens=None, extra=None):
        sent["system"] = system
        ids = [e["id"] for e in json.loads(user)["lines"]]
        return {
            "source_language": "ar",
            "lines": [{"id": i, "text": f"EN {i}"} for i in ids],
        }

    monkeypatch.setattr(backend.client, "chat_json", chat)
    monkeypatch.setattr(backend, "check_model", lambda: [backend.model])
    path, result = translate.translate_file(
        _transcript(tmp_path, ARABIC), backend=backend
    )
    assert sent["system"] == three
    assert result.row()["prompt_version"] == "translate-3"
    assert any(
        "prompt translate-3" in p.text for p in Document(str(path)).paragraphs[:8]
    )
    with pytest.raises(translate.TranslationError, match="unknown prompt"):
        translate.DKFZ(prompt="translate-9")


def _cli(monkeypatch, backend):
    """translate.main with a stand-in for the DKFZ backend."""
    monkeypatch.setattr(translate, "backend_for", lambda *a: backend)


def test_a_folder_is_translated_file_by_file_and_recorded(
    tmp_path, monkeypatch, capsys
):
    """The owner ran the same file loop by hand five times (2026-10-28)."""
    from audio_to_insight import config

    for name in ("ID1", "ID2"):
        _transcript(tmp_path, ARABIC, name=name)
    (tmp_path / "ID3_transcript.docx").write_bytes(b"not reviewed: ignored")
    _cli(monkeypatch, Fake(_english))
    assert translate.main([str(tmp_path)]) == 0
    assert (tmp_path / "ID1_TRANSLATED.docx").exists()
    assert (tmp_path / "ID2_TRANSLATED.docx").exists()
    assert "Done: 2 translated, 0 skipped, 0 not translated." in capsys.readouterr().out
    rows = [
        json.loads(line)
        for line in (config.home_dir() / "state" / translate.LOG_NAME)
        .read_text()
        .splitlines()
    ]
    assert [r["translated_file"] for r in rows] == [
        "ID1_TRANSLATED.docx",
        "ID2_TRANSLATED.docx",
    ]
    assert all(r["outcome"] == "translated" for r in rows)
    for _, _, _, text in ARABIC:  # numbers and names only, never text
        if text != "[laughs]":
            assert text not in json.dumps(rows, ensure_ascii=False)
    # Again: everything is done, so nothing is sent and nothing overwritten.
    backend = Fake(_english)
    _cli(monkeypatch, backend)
    assert translate.main([str(tmp_path)]) == 0
    assert backend.calls == []
    assert "0 translated, 2 skipped" in capsys.readouterr().out


def test_the_usage_limit_stops_a_folder_run(tmp_path, monkeypatch, capsys):
    for name in ("ID1", "ID2"):
        _transcript(tmp_path, ARABIC, name=name)

    class Limited(Fake):
        def translate(self, language, context, lines):
            raise translate.QuotaReached(
                "DKFZ API: the server's usage limit is reached"
            )

    backend = Limited()
    _cli(monkeypatch, backend)
    assert translate.main([str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "Stopped: the rest waits until the limit resets." in err
    assert not list(tmp_path.glob("*_TRANSLATED.docx"))


def test_ctrl_c_stops_without_a_traceback_or_half_a_file(tmp_path, monkeypatch, capsys):
    src = _transcript(tmp_path, ARABIC)

    class Interrupted(Fake):
        def translate(self, language, context, lines):
            raise KeyboardInterrupt

    _cli(monkeypatch, Interrupted())
    assert translate.main([str(src)]) == 130
    assert "Stopped (Ctrl+C)" in capsys.readouterr().err
    assert not list(tmp_path.glob("*_TRANSLATED*"))

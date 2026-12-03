"""Translate a reviewed transcript into English (docs/design/TRANSLATION.md).

    python -m audio_to_insight.translate REC001_transcript_CORRECTED.docx

Only a reviewer's `_CORRECTED` file is translated (the rename is the
de-identification control), into `<name>_TRANSLATED.docx` beside it or in
`--out-dir`; an existing translation is never overwritten. Every translated
line keeps the timestamp of its source line, exactly as written there, and
speaker labels are kept as they are (owner, 2026-10-27).

Lines go to the model in windows of consecutive lines, with the lines
before them as context, never one by one: interview lines are short, and a
sentence often runs over two of them. Each line must come back as its own
line, and every line is checked (`check_line`). A window with a problem is
tried once more in halves; what still fails is marked in the DOCX
("[TRANSLATION CHECK: ...]") and counted, never dropped.

Two backends, one client (llm.Client) and one way to translate: `dkfz`,
DKFZ's API, the model by its exact ID, never an alias (the text leaves the
Mac only for DKFZ's servers, owner's decision; the key is read from
DKFZ_API_KEY), and `ollama`, a model in Ollama on this Mac.

Nothing of the text is logged: the log and the returned row hold counts and
file names only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from audio_to_insight import docx_export, llm, report, services
from audio_to_insight.score import (
    BIDI_MARKS,
    BRACKETED,
    LINE,
    SPEAKER_LABEL,
    NotADocx,
    docx_lines,
)

logger = logging.getLogger(__name__)

# translate-4 (owner, 2026-10-28): translate-3's smoother English plus the
# rule against repairing garbled transcript text. translate-2 and
# translate-3 stay available (--prompt) to reproduce the comparison.
PROMPT_VERSION = "translate-4"
TARGET = "en"
# The translation model of each service is in config/services.yaml
# (translation_model): on DKFZ GLM 5.3 Flash, thinking off (owner,
# 2026-10-28, after the blind comparison of three interviews: the best
# quality score, clearly above DeepL, and about 8 times faster than Gemma 4
# at the fewest tokens); on Blablador its closest equivalent (owner,
# 2026-10-31).
DKFZ_MODEL = services.translation_model("dkfz")
BLABLADOR_MODEL = services.translation_model("blablador")
WINDOW = 40  # lines translated per request
CONTEXT = 10  # lines before them, sent as context only
# One window normally takes 30 to 220 s. A request that hangs (Qwen 3.6
# once, 2026-10-28) gives up after this and the window is tried again in
# halves. No cap on the answer's length: models that reason first count
# their reasoning against it, and a cap stopped Qwen and GLM before they
# wrote any translation.
WINDOW_TIMEOUT = 300

# Thinking is off for translation unless asked (--thinking); how it is
# switched off per model family is the client's (llm.NO_THINKING).


SYSTEM_PROMPT = """\
You translate interview transcripts into English for qualitative research.
Researchers will code and quote your English, so it must say exactly what
the speaker said, in English a native speaker would actually use.

Faithful (never break these):
- Translate every line, and only that line. Add no information, leave none
  out, do not summarize.
- Do not interpret. Translate a term as said and keep it the same throughout:
  do not turn a general word into a specific one (a "crisis" or an "attack"
  stays that, never a named illness or diagnosis), and do not add reasons,
  feelings or facts the speaker did not say.
- Keep exactly, untranslated: anything in square brackets (study codes and
  placeholders such as [ID3] or [NAME], notes such as [inaudible] or
  [laughs]), numbers, and names of people, places or institutions.
- A sentence often continues on the next line. Keep each line's meaning on
  its own line, split where the source splits.

Readable (just as important):
- Translate meaning, not words. Use natural English word order and grammar;
  restructure the sentence freely. A word-for-word rendering that a native
  speaker would not say is a mistranslation, even if every word is right.
- Idioms, set phrases and doubled words ("slowly slowly", "new new")
  are translated by what they mean in that language ("bit by bit", "only
  just"), never word for word. The same for phrases such as "there is
  nothing in me", which means "I have no memory of it".
- Spoken style stays spoken: keep the speaker's own voice, hesitations,
  false starts and repetitions that carry meaning or emphasis ("I thought
  and thought"). A filler word ("I mean", "you know", "well", "like")
  stays only where the speaker uses one, as the one natural English
  filler; never stack or invent fillers.

Notes (the only ones allowed):
- [?] after a line you could not understand or that is ambiguous: translate
  it as well as possible and add [?]. Never guess silently.
- A word with no English equivalent (a dialect term, a local institution, a
  culturally specific expression): the closest translation followed by the
  original in square brackets, for example "aunt [khala]". Not for ordinary
  words that have an English equivalent.
- Code-switching: text already in English stays as it is; text in a third
  language is translated and marked, for example "[from French: ...]".
- No other notes or comments: no [sic], no explanations, no guesses about
  what was meant.

You get JSON with the source language (or "unknown"), "context" (the lines
just before, for understanding only: do not translate them) and "lines" to
translate, each with an id. Answer JSON only: "source_language" (the ISO
639-1 code of the source, for example "ar"), and "lines": every id you were
given in "lines", exactly once, each with its English "text"."""

# translate-3 (owner, 2026-10-28): the same faithfulness rules, smoother
# English; tested blind against translate-2 and DeepL.
SYSTEM_PROMPT_3 = """\
You translate interview transcripts into English for qualitative research.
Researchers will code and quote your English, so it must say exactly what
the speaker said, in English a native speaker would actually use.

Faithful (never break these):
- Translate every line, and only that line. Add no information, leave none
  out, do not summarize.
- Do not interpret. Translate a term as said and keep it the same throughout:
  do not turn a general word into a specific one (a "crisis" or an "attack"
  stays that, never a named illness or diagnosis), and do not add reasons,
  feelings or facts the speaker did not say.
- Keep exactly, untranslated: anything in square brackets (study codes and
  placeholders such as [ID3] or [NAME], notes such as [inaudible] or
  [laughs]), numbers, and names of people, places or institutions.
- A sentence often continues on the next line. Keep each line's meaning on
  its own line, split where the source splits.

Readable (just as important; owner, 2026-10-28: smoother, as a skilled
human translator of interviews would write it):
- Write fluent, natural English that a reader understands on first
  reading. Translate meaning, not words: restructure the sentence freely,
  use natural word order, tense and grammar. A word-for-word rendering a
  native speaker would not say is a mistranslation, even if every word is
  right.
- Idioms, set phrases and doubled words ("slowly slowly", "new new") are
  translated by what they mean in that language ("bit by bit", "only
  just"), never word for word. The same for phrases such as "there is
  nothing in me", which means "I have no memory of it".
- Fillers that carry no meaning ("I mean", "you know", "like", "so",
  "well", and their equivalents such as "yani", "hani", "znachit") are
  left out. Keep a hesitation, repetition or filler only where it shows
  something about the speaker: emphasis ("I thought and thought"),
  doubt, distress, reluctance or searching for words.
- Keep the speaker's voice and attitude exactly: anger, irony, doubt,
  fear, politeness, distance and warmth come through as strongly as in
  the source, never softened or heightened. Keep who says what: the
  person (I, you, she, they), the tense and whether something is a
  question.
- Quoted speech (what someone else said to the speaker) goes in quotation
  marks when the source quotes it.
- A broken or unfinished sentence stays unfinished, written so it still
  reads well (end it with "..." or a dash). A line that is partly
  unclear: translate what is clear and mark the rest [?]; never fill a gap
  with a guess.

Notes (the only ones allowed):
- [?] after a line you could not understand or that is ambiguous: translate
  it as well as possible and add [?]. Never guess silently.
- A word with no English equivalent (a dialect term, a local institution, a
  culturally specific expression): the closest translation followed by the
  original in square brackets, for example "aunt [khala]". Not for ordinary
  words that have an English equivalent.
- Code-switching: text already in English stays as it is; text in a third
  language is translated and marked, for example "[from French: ...]".
- No other notes or comments: no [sic], no explanations, no guesses about
  what was meant.

You get JSON with the source language (or "unknown"), "context" (the lines
just before, for understanding only: do not translate them) and "lines" to
translate, each with an id. Answer JSON only: "source_language" (the ISO
639-1 code of the source, for example "ar"), and "lines": every id you were
given in "lines", exactly once, each with its English "text"."""

_GARBLED = """\
- The transcript comes from speech recognition, corrected by a reviewer,
  and can still hold garbled or unknown words, slips and mistakes. Never
  repair them: translate what is written, not what was probably meant. An
  unknown or garbled word is kept as it is (spelled in Latin letters) or
  marked [?]; never replace it with a plausible word, name, place, drug,
  diagnosis or institution. A slip stays a slip: "coming from Germany"
  where "to Germany" seems meant is translated as written.
"""
_KEEP = "  placeholders such as [ID3] or [NAME], notes such as [inaudible] or\n  [laughs]), numbers, and names of people, places or institutions.\n"
assert SYSTEM_PROMPT_3.count(_KEEP) == 1
SYSTEM_PROMPT_4 = SYSTEM_PROMPT_3.replace(_KEEP, _KEEP + _GARBLED)

PROMPTS = {
    "translate-2": SYSTEM_PROMPT,
    "translate-3": SYSTEM_PROMPT_3,
    "translate-4": SYSTEM_PROMPT_4,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "source_language": {"type": "string"},
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["source_language", "lines"],
    "additionalProperties": False,
}


class TranslationError(RuntimeError):
    """The file could not be translated; nothing was written."""


class QuotaReached(TranslationError):
    """The API's usage limit is reached: stop, never retry into it."""


# -- reading the reviewer's file ---------------------------------------------


@dataclass
class Unit:
    """One paragraph of the transcript body, in order."""

    kind: str  # "speaker" (kept as is), "line" (timestamped) or "text"
    text: str
    prefix: str = ""  # the timestamp exactly as the reviewer's file has it
    translation: str | None = None
    flag: str | None = None


@dataclass
class Source:
    path: Path
    sha1: str
    language: str | None
    units: list[Unit]

    @property
    def to_translate(self) -> list[Unit]:
        return [u for u in self.units if u.kind != "speaker" and u.text.strip()]


def _paragraphs(path: Path) -> list[tuple[str, bool]]:
    """(text, all bold) per line, in document order: the one DOCX reader
    (score.docx_lines)."""
    try:
        return docx_lines(path)
    except NotADocx as exc:
        raise TranslationError(str(exc)) from exc


def _timed(line: str):
    m = LINE.match(line)
    if m and m["label"] and not (m["open"] or m["range"]):
        return None  # "Duration: 00:21:26" and the like: a header line
    return m


def _header_language(header: list[str]) -> str | None:
    for line in header:
        label, _, value = line.partition(":")
        if label.strip().lower() == "language detected":
            value = value.strip().lower()
            if re.fullmatch(r"[a-z]{2,3}", value):
                return value
    return None


def read_source(path: Path) -> Source:
    """The body of a reviewed transcript: speaker labels, timestamped lines
    and any other text, in order. The header (everything before the first
    speaker label or timestamp) is not translated; its "Language detected"
    line names the source language."""
    path = Path(path)
    raw = [(BIDI_MARKS.sub("", t), bold) for t, bold in _paragraphs(path)]
    first = next((i for i, (t, _) in enumerate(raw) if _timed(t)), None)
    if first is None:
        raise TranslationError(
            f"{path.name}: no timestamped lines found; is it a transcript?"
        )
    start = first
    for i in range(first - 1, -1, -1):  # the speaker label just before it
        text, bold = raw[i]
        if not text.strip():
            continue
        if bold or SPEAKER_LABEL.match(text):
            start = i
        break
    units: list[Unit] = []
    for text, bold in raw[start:]:
        if not text.strip():
            continue
        m = _timed(text)
        if m:
            prefix = text[: m.start("text")].strip()
            units.append(Unit("line", m["text"].strip(), prefix=prefix))
        elif bold or SPEAKER_LABEL.match(text):
            units.append(Unit("speaker", text.strip()))
        else:
            units.append(Unit("text", text.strip()))
    sha1 = hashlib.sha1(path.read_bytes()).hexdigest()
    language = _header_language([t for t, _ in raw[:start]])
    return Source(path=path, sha1=sha1, language=language, units=units)


# -- checks --------------------------------------------------------------------

_NUMBER = re.compile(r"\d+")
_LETTER = re.compile(r"[^\W\d_]")
# Chinese, Japanese and Korean characters each carry about a word: their
# English runs some 3 to 5 times as many characters. Counted as three each
# in the length check, so a correct translation is not flagged (found
# 2026-12-03: an ordinary Chinese line came out 4.3 times longer).
_DENSE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)


def _source_length(text: str) -> int:
    """The source's length in English-like characters (see _DENSE)."""
    return len(text) + 2 * len(_DENSE.findall(text))


_UNITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_NUMBER_WORDS = {w: i for i, w in enumerate(_UNITS)} | {
    w: 20 + 10 * i for i, w in enumerate(_TENS)
}
_SPELLED = re.compile(
    r"\b(" + "|".join(_TENS) + r")[- ](" + "|".join(_UNITS[1:10]) + r")\b"
    r"|\b(" + "|".join(_UNITS + _TENS) + r")\b",
    re.IGNORECASE,
)


def _numbers(text: str) -> Counter:
    # int() reads any script's digits, so Arabic-Indic digits written as
    # Western ones in English still count as the same number.
    return Counter(str(int(n)) for n in _NUMBER.findall(text))


# "a year", "an hour": the article as the number 1, before a unit of time
# or count; "and a half" as the 5 of "1,5" or "1.5" (2026-10-28: the
# smoother prompt writes these).
_ONE_UNIT = re.compile(
    r"\b(a|an)\s+(year|month|week|day|hour|minute|second|time|child)s?\b",
    re.IGNORECASE,
)
_HALF = re.compile(r"\band\s+a\s+half\b|\bhalf\s+an?\b", re.IGNORECASE)


def _spelled(text: str) -> Counter:
    """Numbers written out in English ("three months", "twenty-one"): a
    model may spell what the source wrote in digits (all four models did,
    2026-10-28), which is not a lost number."""
    found: Counter = Counter()
    for tens, unit, single in _SPELLED.findall(text):
        if tens:
            found[str(_NUMBER_WORDS[tens.lower()] + _NUMBER_WORDS[unit.lower()])] += 1
        else:
            found[str(_NUMBER_WORDS[single.lower()])] += 1
    found["1"] += len(_ONE_UNIT.findall(text))
    found["5"] += len(_HALF.findall(text))
    return found


def _is_note(item: str) -> bool:
    """A bracketed comment in English ("[sic]", "[I don't remember]"), which
    the prompt forbids; not [?], "[from French: ...]", or an original word
    kept beside its translation ("aunt [khala]")."""
    inner = item.strip("[]").strip()
    if inner == "?" or inner.lower().startswith("from "):
        return False
    return inner.lower() == "sic" or (
        inner.isascii() and len(re.findall(r"[A-Za-z']+", inner)) >= 2
    )


def check_line(source: str, translation: str | None) -> str | None:
    """What is wrong with one translated line, or None. Catches lost and
    added text, changed brackets and numbers, and untranslated lines; not
    subtle errors (section 4 of the design)."""
    if translation is None or not translation.strip():
        return "missing" if _LETTER.search(source) else None
    for item, count in Counter(BRACKETED.findall(source)).items():
        if translation.count(item) < count:
            return "bracket changed"
    if _numbers(source) - _numbers(translation) - _spelled(translation):
        return "number missing"
    kept = set(BRACKETED.findall(source))
    if any(
        _is_note(item) and item not in kept for item in BRACKETED.findall(translation)
    ):
        return "note added"
    if translation.strip() == source.strip() and any(
        not ch.isascii() for ch in _LETTER.findall(source)
    ):
        return "untranslated"
    if len(source) >= 20 or _DENSE.search(source):
        length = _source_length(source)
        if length >= 20 and not 0.25 <= len(translation) / length <= 4:
            return "length"
    return None


# -- the model -----------------------------------------------------------------


class Backend(Protocol):
    name: str
    model: str

    def translate(
        self, language: str | None, context: list[str], lines: list[str]
    ) -> tuple[str | None, list[str | None]]:
        """(source language as the model names it, one translation or None
        per line). Raises TranslationError when the model cannot be used."""


def _payload(language, context, lines) -> str:
    """What the instructed models get: the lines by id, context apart."""
    offset = len(context)
    return json.dumps(
        {
            "source_language": language or "unknown",
            "target_language": TARGET,
            "context": [{"id": i, "text": t} for i, t in enumerate(context)],
            "lines": [{"id": offset + i, "text": t} for i, t in enumerate(lines)],
        },
        ensure_ascii=False,
    )


def parse_answer(answer: dict, offset: int, n: int) -> tuple[str | None, list]:
    """(the source language the model names, one text or None per line).
    Ids are matched, never trusted: a line given twice counts as lost."""
    out: list[str | None] = [None] * n
    seen: Counter = Counter()
    for entry in answer.get("lines") or []:
        try:
            index = int(entry["id"]) - offset
            text = str(entry["text"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= index < n:
            seen[index] += 1
            out[index] = text
    for index, count in seen.items():
        if count > 1:  # the same line twice: which one is meant is unknown
            out[index] = None
    detected = str(answer.get("source_language") or "").strip().lower() or None
    return detected, out


@dataclass
class Model:
    """A model through the one client (llm.Client): DKFZ's API, Blablador
    at FZJ, or a model in Ollama on this Mac. The same rules (PROMPTS), the
    same JSON answer (SCHEMA, held to by the server), the same windows and
    checks for all (owner, 2026-10-30: "as unified as possible"); only the
    model differs."""

    model: str = ""
    backend: str = "dkfz"
    prompt: str = PROMPT_VERSION  # a key of PROMPTS
    thinking: bool = False  # off for translation; True only when asked
    window: int = WINDOW
    url: str = ""
    client: object = None

    def __post_init__(self):
        if self.prompt not in PROMPTS:
            raise TranslationError(
                f"unknown prompt {self.prompt!r}; use one of {', '.join(PROMPTS)}"
            )
        if self.client is None:
            # DKFZ's servers and Blablador (FZJ, within Helmholtz) are
            # allowed destinations for translation when chosen by name
            # (owner's decisions, 2026-10-08 and 2026-10-16); Ollama only on
            # this Mac; any other address is refused by the client.
            try:
                self.client = llm.Client(
                    model=self.model,
                    backend=self.backend,
                    base_url=self.url or None,
                    allow_cloud=self.backend in REMOTE,
                    thinking=self.thinking,
                    timeout=WINDOW_TIMEOUT
                    if self.backend in REMOTE
                    else OLLAMA_TIMEOUT,
                )
            except llm.LLMError as exc:
                raise TranslationError(str(exc)) from exc

    @property
    def name(self) -> str:
        return self.backend

    @property
    def extra(self) -> dict:
        return getattr(self.client, "extra", {})

    @property
    def details(self) -> dict:
        return getattr(self.client, "details", {})

    @property
    def host(self) -> str:
        return getattr(self.client, "host", "")

    @property
    def thinking_state(self) -> str | None:
        return getattr(self.client, "thinking_state", None)

    def _error(self, exc: Exception) -> TranslationError:
        text = str(exc)
        if self.backend in REMOTE:
            text = f"{llm.LABELS[self.backend]}: {text}"
            if isinstance(exc, llm.RateLimited):
                return QuotaReached(text)
        return TranslationError(text)

    def check_model(self) -> list[str]:
        """The model must be offered (a retired model stops translation
        instead of being replaced unnoticed); a model in Ollama must be
        pulled and local, and is recorded exactly."""
        try:
            return self.client.check_model()
        except llm.LLMError as exc:
            error = self._error(exc)
            where = services.field(self.backend, "where")
            if where and (llm.unreachable(exc) or llm.timed_out(exc)):
                # Where the service answers (services.yaml): DKFZ's API only
                # inside DKFZ's network, so "not reachable" is no file's fault.
                error = TranslationError(f"{error}; it answers {where}")
            raise error from exc

    def translate(self, language, context, lines):
        try:
            answer = self.client.chat_json(
                PROMPTS[self.prompt], _payload(language, context, lines), SCHEMA
            )
        except llm.LLMError as exc:
            raise self._error(exc) from exc
        return parse_answer(answer, len(context), len(lines))


@dataclass
class DKFZ(Model):
    """DKFZ's API (section 3a of the design)."""

    model: str = DKFZ_MODEL
    backend: str = "dkfz"


@dataclass
class Blablador(Model):
    """Helmholtz Blablador at FZJ, for a collaborator outside DKFZ (owner,
    2026-10-31). Its model by default: the closest equivalent of DKFZ's
    (services.yaml). Blablador names models by aliases whose model can
    change, so the one behind the alias is recorded in every row and
    header."""

    model: str = BLABLADOR_MODEL
    backend: str = "blablador"


# A model on this Mac, through Ollama (owner's decisions, 2026-10-30): its
# MLX engine on Apple Silicon, small models first, tried on the three
# interviews of the comparison before anything enters a run. Only
# instructed models are candidates: translation-only models take no rules.
# Only this Mac: a non-local address and Ollama's cloud models are refused.
OLLAMA_TIMEOUT = 900  # a small Mac's first window also loads the model


@dataclass
class Ollama(Model):
    """A model in Ollama on this Mac. Nothing leaves the Mac."""

    backend: str = "ollama"


# -- translating -----------------------------------------------------------------


@dataclass
class Result:
    source: Source
    language: str | None
    backend: str
    model: str
    english: bool = False  # the source is English: nothing translated
    windows: int = 0
    calls: int = 0
    retries: int = 0
    flagged: Counter = field(default_factory=Counter)
    seconds: float = 0.0
    thinking: str | None = None  # "off" or "on"
    prompt_version: str = PROMPT_VERSION
    tokens_in: int | None = None  # as the API counts them (its usage limit)
    tokens_out: int | None = None
    # A local model, exactly (Ollama's digest, quantization, version).
    model_details: dict | None = None

    def row(self) -> dict:
        """Numbers and file names only (state/translation.jsonl)."""
        units = self.source.to_translate
        return {
            "translated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_file": self.source.path.name,
            "source_sha1": self.source.sha1,
            "source_bytes": (
                self.source.path.stat().st_size if self.source.path.exists() else None
            ),
            "source_language": self.language,
            "english": self.english,
            "backend": self.backend,
            "model": self.model,
            "thinking": self.thinking,
            "prompt_version": self.prompt_version,
            "git_sha": os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"),
            "lines": len(units),
            "characters": sum(len(u.text) for u in units),
            "windows": self.windows,
            "calls": self.calls,
            "retries": self.retries,
            "flagged_lines": sum(self.flagged.values()),
            "flagged_by_check": dict(self.flagged),
            "seconds": round(self.seconds, 1),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "model_details": self.model_details,
        }


def _failure(exc: Exception) -> str:
    """Why a window failed, without the answer's text (it is interview
    content and must not reach the log)."""
    if llm.timed_out(exc):
        return f"no answer within {WINDOW_TIMEOUT} s"
    if llm.cut_off(exc):
        return "the answer ran past its length limit"
    if llm.unreachable(exc):
        return "the API could not be reached"
    return "no usable answer"


def translate(source: Source, backend: Backend) -> Result:
    """Fill in every unit's translation (or flag). English sources are left
    as they are (result.english)."""
    result = Result(source, source.language, backend.name, backend.model)
    result.prompt_version = getattr(backend, "prompt", PROMPT_VERSION)
    thinking = getattr(backend, "thinking", None)
    result.thinking = getattr(backend, "thinking_state", None) or (
        None if thinking is None else ("on" if thinking else "off")
    )
    if source.language == TARGET:
        result.english = True
        return result
    units = source.to_translate
    texts = [u.text for u in units]
    started = time.monotonic()
    window = int(getattr(backend, "window", WINDOW) or WINDOW)
    result.model_details = getattr(backend, "details", None) or None

    def ask(lo: int, hi: int) -> list[str | None]:
        result.calls += 1
        detected, out = backend.translate(
            result.language, texts[max(0, lo - CONTEXT) : lo], texts[lo:hi]
        )
        if result.language is None and detected:
            result.language = detected
        return out

    total = -(-len(units) // window)
    # Progress, numbers only (never text): one window can take minutes.
    logger.info(
        "Translating %s: %d lines in %d windows of %d, %s on %s",
        source.path.name,
        len(units),
        total,
        window,
        backend.model,
        backend.name,
    )
    for lo in range(0, len(units), window):
        hi = min(lo + window, len(units))
        result.windows += 1
        logger.info(
            "  window %d of %d (lines %d-%d) ...", result.windows, total, lo + 1, hi
        )
        asked = time.monotonic()
        try:
            out = ask(lo, hi)
        except QuotaReached:
            raise
        except TranslationError as exc:
            # A hung or broken answer: once more in halves (below); if they
            # fail too, the file stops.
            logger.info(
                "  window %d: %s; trying again in halves",
                result.windows,
                _failure(exc),
            )
            out = [None] * (hi - lo)
        if result.language == TARGET and lo == 0 and source.language is None:
            result.english = True  # the model says it is English: stop here
            break
        problems = [check_line(texts[i], out[i - lo]) for i in range(lo, hi)]
        if any(problems):
            # Once more in halves, each with its own context.
            result.retries += 1
            mid = lo + (hi - lo + 1) // 2
            again = (ask(lo, mid) if mid > lo else []) + (
                ask(mid, hi) if hi > mid else []
            )
            for i in range(lo, hi):
                first, second = out[i - lo], again[i - lo]
                if problems[i - lo] is None:
                    continue
                if check_line(texts[i], second) is None:
                    out[i - lo] = second
                    problems[i - lo] = None
                elif second and second.strip():
                    out[i - lo] = second
                    problems[i - lo] = check_line(texts[i], second)
                else:
                    problems[i - lo] = check_line(texts[i], first)
        for i in range(lo, hi):
            units[i].translation = out[i - lo]
            units[i].flag = problems[i - lo]
            if units[i].flag:
                result.flagged[units[i].flag] += 1
        logger.info(
            "  window %d of %d done in %.0f s, %d flagged",
            result.windows,
            total,
            time.monotonic() - asked,
            sum(1 for p in problems if p),
        )
    result.seconds = time.monotonic() - started
    client = getattr(backend, "client", None) or backend
    if hasattr(client, "prompt_tokens"):
        result.tokens_in = client.prompt_tokens
        result.tokens_out = client.completion_tokens
    logger.info(
        "Translated %s: %d lines, %d windows, %d calls, %d flagged",
        source.path.name,
        len(units),
        result.windows,
        result.calls,
        sum(result.flagged.values()),
    )
    return result


# -- writing the translation -------------------------------------------------------


def translated_name(corrected: Path) -> str:
    """REC001_transcript_CORRECTED.docx -> REC001_transcript_TRANSLATED.docx"""
    return report.translated_name(Path(corrected).name)  # the one rule


def write_docx(result: Result, out: Path, where: str) -> Path:
    """The pipeline's transcript layout (timestamp, speaker, text), left to
    right, with a header saying what made it. Written to a temporary file
    and moved into place, so a failure never leaves half a translation."""
    from docx import Document

    source = result.source
    doc = Document()
    docx_export.title(doc, "Interview translation")
    meta = docx_export.meta_line
    meta(doc, "Source", source.path.name)
    meta(doc, "Source SHA-1", source.sha1)
    meta(doc, "Source language", result.language or "unknown")
    meta(doc, "Translated to", "English")
    meta(
        doc,
        "Machine translation",
        f"{result.model}{f', thinking {result.thinking}' if result.thinking else ''}, "
        f"{where}, prompt {result.prompt_version}, "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
    )
    d = result.model_details or {}
    if d.get("digest"):
        meta(
            doc,
            "Local model",
            f"{d.get('parameters') or '?'}, {d.get('quantization') or '?'}, "
            f"digest {d.get('digest') or '?'}, Ollama {d.get('ollama') or '?'}",
        )
    if d.get("serves"):
        meta(doc, "Model behind the name", str(d["serves"]))
    if os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"):
        meta(doc, "Pipeline version", os.environ["AUDIO_TO_INSIGHT_GIT_SHA"])
    flagged = sum(result.flagged.values())
    doc.add_paragraph()
    docx_export.note(
        doc,
        "Unreviewed machine translation, for analysis. Every line keeps the "
        "timestamp of its line in the source transcript.",
        italic=True,
    )
    if flagged:
        docx_export.note(
            doc,
            f"{flagged} line(s) failed an automatic check and are marked "
            "[TRANSLATION CHECK: ...]; compare them with the source.",
            warning=True,
        )
    doc.add_paragraph()

    for unit in source.units:
        if unit.kind == "speaker":
            docx_export.speaker_line(doc, unit.text)
            continue
        text = unit.translation if unit.translation is not None else ""
        flag = None
        if unit.flag:
            flag = f"[TRANSLATION CHECK: {unit.flag}] "
            if not text.strip():
                text = "[TRANSLATION MISSING]"
        elif not text.strip():
            text = unit.text  # nothing to translate (numbers, brackets only)
        docx_export.transcript_line(doc, unit.prefix, text, flag=flag)

    props = doc.core_properties
    props.title = translated_name(source.path)
    props.comments = json.dumps(
        {
            "source_sha1": source.sha1,
            "backend": result.backend,
            "model": result.model,
            "thinking": result.thinking,
            "prompt_version": result.prompt_version,
        }
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".docx.part")
    os.close(fd)
    try:
        doc.save(tmp)
        if out.exists():  # appeared meanwhile: still never overwritten
            raise TranslationError(f"{out.name} exists; not overwritten")
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return out


def translate_file(
    corrected: Path, out_dir: Path | None = None, backend: Backend | None = None
) -> tuple[Path | None, Result]:
    """Translate one `_CORRECTED` file. Returns (the translation's path, or
    None for an English source, and the result)."""
    corrected = Path(corrected).expanduser()
    if not corrected.is_file():
        here = sorted(p.name for p in corrected.parent.glob("*.docx"))
        raise TranslationError(
            f"{corrected} not found. "
            + (
                f"The .docx files in {corrected.parent}: {', '.join(here)}"
                if here
                else f"There is no .docx file in {corrected.parent}."
            )
            + ' Tip: type FILE=" and drag the file into Terminal.'
        )
    if not report.CORRECTED.search(corrected.name):
        raise TranslationError(
            f"{corrected.name}: only a reviewed file (..._CORRECTED.docx) is translated"
        )
    out = Path(out_dir or corrected.parent) / translated_name(corrected)
    if out.exists():
        raise TranslationError(f"{out.name} exists already; it is never overwritten")
    source = read_source(corrected)
    backend = backend or DKFZ()
    if hasattr(backend, "check_model"):
        logger.info("Checking %s (%s) ...", backend.name, backend.host)
        backend.check_model()
    result = translate(source, backend)
    if result.english:
        return None, result
    where = (
        f"{llm.LABELS[backend.name]} ({backend.host})"
        if backend.name in REMOTE
        else getattr(backend, "host", "this Mac")
    )
    return write_docx(result, out, where), result


LOG_NAME = "translation.jsonl"


def record(
    result: Result, outcome: str, translated: Path | None, project: str | None = None
) -> None:
    """One row per file in state/translation.jsonl: numbers and file names,
    never text (thesis data, like the transcription bench rows), through
    the one row writer (bench.append_row). `project`: in a run (the backup
    of a project's records takes its own rows)."""
    from audio_to_insight import bench
    from audio_to_insight.config import state_path

    row = result.row() | {
        "outcome": outcome,
        "translated_file": translated.name if translated else None,
    }
    if project:
        row["project"] = project
    bench.append_row(state_path() / LOG_NAME, row)


def _sources(target: Path) -> list[Path]:
    """The reviewed files to translate: the one given, or every
    ..._CORRECTED.docx in a folder given (not its subfolders)."""
    target = target.expanduser()
    if target.is_dir():
        found = sorted(
            p
            for p in target.iterdir()
            if p.suffix.lower() == ".docx"
            and report.CORRECTED.search(p.name)
            and not p.name.startswith(("~$", "."))  # Word's lock files
        )
        if not found:
            raise TranslationError(f"no ..._CORRECTED.docx in {target}")
        return found
    return [target]


def _summary(result: Result, path: Path) -> str:
    row = result.row()
    tokens = (
        f", {row['tokens_in'] + row['tokens_out']} tokens"
        if row["tokens_in"] is not None
        else ""
    )
    return (
        f"Wrote {path} ({row['lines']} lines, {row['flagged_lines']} flagged, "
        f"{row['seconds']} s{tokens})."
    )


# Every service in config/services.yaml; the remote ones (type openai) are
# the owner's cleared destinations for reviewed transcripts.
BACKENDS = services.names()
REMOTE = services.remote()


def backend_for(
    model: str | None,
    thinking: bool,
    prompt: str,
    backend: str | None = None,
    window: int | None = None,
) -> Backend:
    """The backend a run uses (tests put a stand-in here); without one,
    this machine's choice (services.default_backend)."""
    backend = backend or services.default_backend()
    if backend == "ollama":
        return Ollama(
            model=model or "", thinking=thinking, prompt=prompt, window=window or WINDOW
        )
    # Any OpenAI-compatible service, its model from services.yaml unless
    # named.
    return Model(
        model=model or services.translation_model(backend),
        backend=backend,
        thinking=thinking,
        prompt=prompt,
        window=window or WINDOW,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="audio_to_insight.translate")
    p.add_argument(
        "corrected",
        type=Path,
        help="a ..._CORRECTED.docx, or a folder: every ..._CORRECTED.docx in it",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--backend",
        default=None,
        choices=BACKENDS,
        help="dkfz (the DKFZ API), blablador (Helmholtz Blablador at FZJ) or "
        "ollama (a model on this Mac); default: this machine's choice at "
        "make setup (AUDIO_TO_INSIGHT_BACKEND), else dkfz",
    )
    p.add_argument(
        "--model",
        default=None,
        help=f"the model (default for dkfz: {DKFZ_MODEL}; for blablador: "
        f"{BLABLADOR_MODEL}; for ollama: required, "
        "as ollama list names it)",
    )
    p.add_argument(
        "--prompt",
        default=PROMPT_VERSION,
        choices=sorted(PROMPTS),
        help=f"prompt version (default {PROMPT_VERSION}), the same for every backend",
    )
    p.add_argument(
        "--window",
        type=int,
        default=None,
        help=f"lines per request (default {WINDOW}); smaller for small models",
    )
    p.add_argument(
        "--thinking",
        action="store_true",
        help="let a reasoning model think (off by default: slower, costlier)",
    )
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        sources = _sources(args.corrected)
        backend = backend_for(
            args.model, args.thinking, args.prompt, args.backend, args.window
        )
    except TranslationError as exc:
        print(f"Not translated: {exc}", file=sys.stderr)
        return 1
    folder = len(sources) > 1 or args.corrected.expanduser().is_dir()
    done = skipped = failed = 0
    try:
        for source in sources:
            out = Path(args.out_dir or source.parent).expanduser() / translated_name(
                source
            )
            if folder and out.exists():
                skipped += 1  # never overwritten; a folder run simply goes on
                print(f"{source.name}: translated already ({out.name}), skipped.")
                continue
            try:
                path, result = translate_file(source, args.out_dir, backend)
            except QuotaReached as exc:
                print(f"Not translated: {exc}", file=sys.stderr)
                print(
                    "Stopped: the rest waits until the limit resets.", file=sys.stderr
                )
                _notify_done(done, skipped, failed, stopped=True)
                return 1
            except TranslationError as exc:
                failed += 1
                print(f"Not translated: {exc}", file=sys.stderr)
                continue
            if path is None:
                skipped += 1
                record(result, "english", None)
                print(f"{source.name} is in English: nothing to translate.")
                continue
            done += 1
            record(result, "translated", path)
            print(_summary(result, path))
    except KeyboardInterrupt:
        print(
            "\nStopped (Ctrl+C). The file being translated was not written; "
            "finished files are kept. Run the same command again: it goes on.",
            file=sys.stderr,
        )
        return 130
    if folder:
        print(f"Done: {done} translated, {skipped} skipped, {failed} not translated.")
    _notify_done(done, skipped, failed)
    return 1 if failed else 0


def _notify_done(done: int, skipped: int, failed: int, stopped: bool = False) -> None:
    """A Mac notification at the end (notify.py): counts only."""
    from audio_to_insight import notify

    message = f"{done} translated, {skipped} skipped, {failed} not translated"
    if stopped:
        message += "; stopped at the usage limit"
    notify.send(message, subtitle="Translation finished")


if __name__ == "__main__":
    sys.exit(main())

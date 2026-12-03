"""AI coding, one way for every use (owner, 2026-10-31): coding in the run
(audio_to_insight/coding_step.py) and the coding evaluation
(coding_eval.py; the kickstart, by hand, was retired the same day: the two
cover it). One reader, one prompt (prompts.PROMPT_VERSION), one
model client (audio_to_insight.llm), one way to locate quotes and merge
themes, one .qdpx writer, one record.

The guarantees:
- The model reads the transcript's timestamped lines, as the reviewer left
  them (translate.read_source, the reader every translation uses), never
  the DOCX header.
- Every quote is located in the real text (quotes.locate: exact, or with
  case, whitespace, quote marks and the optional marks of Arabic and
  Persian writing ignored; never fuzzy); anything else is rejected and
  counted, never coded.
- Merging themes never loses a located coding: a candidate the model drops
  keeps its own name.
- The AI is its own coder in the .qdpx; the human reviewer comes first
  (QualCoder's current coder after import).
- Every answer is kept (Coder's folder), so a stopped run goes on without
  asking, or paying, twice.
- Records hold numbers, file names and settings, never text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from analysis import prompts
from analysis.qdpx import Code, Coding, Document, Project, write_qdpx
from analysis.quotes import locate, split_chunks
from audio_to_insight import llm

logger = logging.getLogger(__name__)

MODES = ("whole", "chunks")
CHUNK_CHARS = 6000
MAX_THEMES = {"whole": 15, "chunks": 6}
MAX_CODES = 25
LOG_NAME = "coding.jsonl"

LANGUAGE_NAMES = {
    "ar": "Arabic", "de": "German", "en": "English", "es": "Spanish",
    "fa": "Persian", "fr": "French", "ka": "Georgian", "ku": "Kurdish",
    "ps": "Pashto", "ru": "Russian", "tr": "Turkish", "uk": "Ukrainian",
    "ur": "Urdu",
}  # fmt: skip


class CodingError(RuntimeError):
    pass


# -- the transcript ------------------------------------------------------------


@dataclass
class Transcript:
    """One version of one interview, as the model and the .qdpx see it: one
    line per transcript line, the timestamp at its start. `keys[i]` is the
    timestamp of text line i (None for speaker labels and untimed text), the
    same in both versions of an interview."""

    interview: str
    language: str  # "original" or "english"
    code: str | None  # the language's code (ar, de ...), from the header
    path: Path
    text: str
    keys: list[str | None]
    line_starts: list[int]
    sha256: str

    def lines_of(self, start: int, end: int) -> set[str]:
        """The timestamps of the lines a passage touches."""
        found = set()
        for i, line_start in enumerate(self.line_starts):
            line_end = (
                self.line_starts[i + 1]
                if i + 1 < len(self.line_starts)
                else len(self.text)
            )
            if line_start < end and start < line_end and self.keys[i]:
                found.add(self.keys[i])
        return found


def _key(prefix: str) -> str:
    """A timestamp as a key: digits and separators only, so direction marks,
    brackets and spacing that differ between the versions do not count."""
    return re.sub(r"[^0-9:.,>-]", "", prefix)


def read_transcript(path: Path, interview: str, language: str) -> Transcript:
    """`language`: "original" (the language its header names) or "english"
    (a translation)."""
    from audio_to_insight import translate  # the reader every translation uses

    try:
        source = translate.read_source(path)
    except translate.TranslationError as exc:
        raise CodingError(str(exc)) from exc
    lines, keys = [], []
    for unit in source.units:
        if unit.kind == "line":
            lines.append(f"{unit.prefix} {unit.text}".strip())
            keys.append(_key(unit.prefix) or None)
        elif unit.text.strip():
            lines.append(unit.text.strip())
            keys.append(None)
    starts, offset = [], 0
    for line in lines:
        starts.append(offset)
        offset += len(line) + 1
    text = "\n".join(lines) + "\n"
    return Transcript(
        interview=interview,
        language=language,
        code=source.language if language == "original" else "en",
        path=path,
        text=text,
        keys=keys,
        line_starts=starts,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


# -- one run: one model, one mode, one language --------------------------------


@dataclass
class Run:
    """One model, one mode, one language, over every interview."""

    model: str
    mode: str
    language: str
    documents: int = 0
    calls: int = 0
    reused: int = 0  # answers taken from the Coder's folder
    seconds: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    failed: int = 0
    quotes_proposed: int = 0
    quotes_located: int = 0
    rejected: list[dict] = field(default_factory=list)
    # (interview, candidate theme, start, end) in that interview's text
    found: list[tuple[str, str, int, int]] = field(default_factory=list)
    candidates: dict[str, str] = field(default_factory=dict)
    summaries: dict[str, list[str]] = field(default_factory=dict)
    mapping: dict[str, str] = field(default_factory=dict)
    definitions: dict[str, str] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.model} | {self.mode} | {self.language}"


class Coder:
    """Asks a model for themes, once per call: answers are kept in
    `folder` under a key of everything that decides them (prompt version,
    the client's settings, the prompts)."""

    def __init__(self, client, folder: Path, context: str):
        self.client = client
        self.folder = folder
        self.context = context
        folder.mkdir(parents=True, exist_ok=True)

    def ask(self, run: Run, transcript: Transcript, part: str, text: str) -> dict:
        language = LANGUAGE_NAMES.get(
            transcript.code or "", transcript.code or "its language"
        )
        system = prompts.SYSTEM.format(language=language, context=self.context)
        user = prompts.CODE.format(
            part=part, max_themes=MAX_THEMES[run.mode], text=text
        )
        return self.call(run, system, user, prompts.SCHEMA)

    def call(self, run: Run, system: str, user: str, schema: dict | None) -> dict:
        """One model call, or its saved answer when the very same call was
        made before."""
        settings = getattr(self.client, "settings", None)
        key = hashlib.sha256(
            json.dumps(
                [
                    prompts.PROMPT_VERSION,
                    settings() if settings else self.client.model,
                    system,
                    user,
                ],
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:24]
        cached = self.folder / f"{key}.json"
        if cached.exists():
            try:
                answer = json.loads(cached.read_text(encoding="utf-8"))
                run.reused += 1
                return answer
            except ValueError:
                cached.unlink()
        before = (
            self.client.seconds,
            self.client.prompt_tokens,
            self.client.completion_tokens,
        )
        answer = self.client.chat_json(system, user, schema)
        run.calls += 1
        run.seconds += self.client.seconds - before[0]
        run.tokens_in += self.client.prompt_tokens - before[1]
        run.tokens_out += self.client.completion_tokens - before[2]
        tmp = cached.with_suffix(".tmp")
        tmp.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cached)
        return answer


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name)).strip().strip(".:;")
    return name[:80]


def candidates_from_answer(answer: dict) -> tuple[str, list[dict]]:
    """(summary, themes with a name and at least one quote)."""
    summary = str(answer.get("summary", "")).strip()
    themes = []
    for theme in answer.get("themes") or []:
        if not isinstance(theme, dict):
            continue
        name = _clean_name(theme.get("name", ""))
        quotes = [q for q in theme.get("quotes") or [] if isinstance(q, str)]
        if name and quotes:
            themes.append(
                {
                    "name": name,
                    "definition": str(theme.get("definition", "")).strip(),
                    "quotes": quotes,
                }
            )
    return summary, themes


def code_run(coder: Coder, run: Run, transcripts: list[Transcript]) -> None:
    """Every transcript, whole or in chunks; every quote located or
    rejected. A used-up API limit or a lost connection stops the run
    (llm.RateLimited, llm.Unreachable: no call's fault); any
    other failed call is counted and the run goes on."""
    for transcript in transcripts:
        run.documents += 1
        run.summaries.setdefault(transcript.interview, [])
        if run.mode == "whole":
            parts = [(0, transcript.text)]
        else:
            parts = split_chunks(transcript.text, CHUNK_CHARS)
        for offset, text in parts:
            part = (
                "whole interview" if run.mode == "whole" else "excerpt of an interview"
            )
            try:
                answer = coder.ask(run, transcript, part, text)
            except (llm.RateLimited, llm.Unreachable):
                raise
            except llm.LLMError as exc:
                run.failed += 1
                logger.error(
                    "%s: %s at %d failed: %s",
                    run.label,
                    transcript.interview,
                    offset,
                    exc,
                )
                continue
            summary, themes = candidates_from_answer(answer)
            if summary:
                run.summaries[transcript.interview].append(summary)
            for theme in themes:
                run.candidates.setdefault(theme["name"], theme["definition"])
                for quote in theme["quotes"]:
                    run.quotes_proposed += 1
                    span = locate(quote, text)
                    if span is not None:
                        span = (span[0] + offset, span[1] + offset)
                    else:
                        span = locate(quote, transcript.text)
                    if span is None:
                        # Counted, never coded; the quote itself stays only
                        # in the local record (interview text).
                        run.rejected.append(
                            {
                                "interview": transcript.interview,
                                "theme": theme["name"],
                                "quote": quote,
                            }
                        )
                        continue
                    run.quotes_located += 1
                    run.found.append((transcript.interview, theme["name"], *span))


def apply_merge(
    answer: dict, candidates: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """The model's merge, applied: every candidate it names goes to its
    code; one it drops keeps its own name, so nothing located is lost."""
    mapping = {name: name for name in candidates}
    definitions = dict(candidates)
    merged_defs: dict[str, str] = {}
    for code in answer.get("codes") or []:
        if not isinstance(code, dict):
            continue
        final = _clean_name(code.get("name", ""))
        if not final:
            continue
        for original in code.get("merges") or []:
            if original in mapping and mapping[original] == original:
                mapping[original] = final
                merged_defs[final] = str(code.get("definition", "")).strip()
    for original, final in mapping.items():
        definitions.setdefault(final, candidates.get(original, ""))
    definitions.update({k: v for k, v in merged_defs.items() if v})
    return mapping, definitions


def merge_themes(coder: Coder, run: Run) -> None:
    """One call per run merges its candidate themes into a codebook; if it
    fails, every candidate keeps its name."""
    used = {
        cand: d
        for cand, d in run.candidates.items()
        if cand in {c for _, c, _, _ in run.found}
    }
    run.mapping = {name: name for name in used}
    run.definitions = dict(used)
    if len(used) <= 1:
        return
    system = prompts.SYSTEM.format(language="English", context=coder.context)
    listing = "\n".join(f"- {n}: {d}" for n, d in sorted(used.items()))
    user = prompts.CONSOLIDATE.format(max_codes=MAX_CODES, candidates=listing)
    try:
        answer = coder.call(run, system, user, None)
    except (llm.RateLimited, llm.Unreachable):
        raise
    except llm.LLMError as exc:
        logger.warning("%s: merging themes failed, names kept: %s", run.label, exc)
        return
    run.mapping, run.definitions = apply_merge(answer, used)


# -- what comes out --------------------------------------------------------------


def lines_by_code(run: Run, transcripts: dict[str, Transcript]) -> dict[str, set]:
    """code -> {(interview, timestamp)} it covers."""
    out: dict[str, set] = {}
    for interview, cand, start, end in run.found:
        code = run.mapping.get(cand, cand)
        lines = transcripts[interview].lines_of(start, end)
        out.setdefault(code, set()).update((interview, k) for k in lines)
    return out


def run_row(run: Run, transcripts: dict[str, Transcript]) -> dict:
    """Numbers only: one row per run, for the CSV and state/coding.jsonl."""
    lines_total = sum(1 for t in transcripts.values() for k in t.keys if k)
    covered = (
        set().union(*lines_by_code(run, transcripts).values()) if run.found else set()
    )
    proposed = run.quotes_proposed
    return {
        "model": run.model,
        "mode": run.mode,
        "language": run.language,
        "interviews": run.documents,
        "calls": run.calls,
        "answers_reused": run.reused,
        "seconds": round(run.seconds, 1),
        "tokens_in": run.tokens_in,
        "tokens_out": run.tokens_out,
        "failed_calls": run.failed,
        "quotes_proposed": proposed,
        "quotes_rejected": len(run.rejected),
        "rejected_share": round(len(run.rejected) / proposed, 3) if proposed else None,
        "codes": len({run.mapping.get(c, c) for _, c, _, _ in run.found}),
        "coded_passages": len(run.found),
        "lines_coded_share": round(len(covered) / lines_total, 3)
        if lines_total
        else None,
    }


def documents(
    run: Run, transcripts: dict[str, Transcript], suffix: str = ""
) -> tuple[list[Document], dict[str, str]]:
    """The run's interviews as .qdpx documents, and the codes they use."""
    docs, codes = [], {}
    for name, t in transcripts.items():
        codings = sorted(
            {
                (run.mapping.get(c, c), s, e)
                for interview, c, s, e in run.found
                if interview == name
            }
        )
        for code, _, _ in codings:
            codes.setdefault(code, run.definitions.get(code, ""))
        docs.append(
            Document(
                name=f"{name} ({suffix})" if suffix else name,
                text=t.text,
                description="AI summary (unreviewed):\n"
                + "\n".join(run.summaries.get(name, [])),
                codings=[Coding(c, s, e) for c, s, e in codings],
            )
        )
    return docs, codes


def write_project(
    path: Path,
    *,
    name: str,
    coder: str,
    reviewer: str,
    category: str,
    docs: list[Document],
    codes: dict[str, str],
    note: str,
    record: dict,
) -> Path:
    """The .qdpx: the reviewer first, the AI as its own coder, the record
    and every prompt as the project memo."""
    write_qdpx(
        Project(
            name=name,
            coder=coder,
            reviewer=reviewer,
            category=category,
            codes=[Code(n, d) for n, d in sorted(codes.items())],
            documents=docs,
            description=(
                note
                + "\n\n"
                + json.dumps(record, indent=2, ensure_ascii=True)
                + "\n\n"
                + prompts.library()
            ),
        ),
        path,
    )
    return path


def record_rows(rows: list[dict], record: dict, tool: str) -> None:
    """Numbers only, one row per run, in state/coding.jsonl (thesis data),
    with what produced it (bench.provenance)."""
    from audio_to_insight import bench
    from audio_to_insight.config import state_path

    context = str(record.get("context") or "")
    for row in rows:
        bench.append_row(
            state_path() / LOG_NAME,
            row
            | {
                "tool": tool,
                "coded_at": record["created"],
                "prompt_version": record["prompt_version"],
                "context_sha1": hashlib.sha1(context.encode()).hexdigest()[:10],
            }
            | ({"project": record["project"]} if record.get("project") else {}),
        )


def client_for(
    model: str, backend: str = "dkfz", allow_cloud: bool = False, base_url=None
) -> llm.Client:
    """The one client, thinking off, the model checked before any text is
    sent (a model the server does not offer, or Ollama has not pulled,
    stops here)."""
    client = llm.Client(
        model=model,
        backend=backend,
        base_url=base_url,
        allow_cloud=allow_cloud,
    )
    client.check_model()
    return client

"""The coding evaluation: which model codes interviews best, whole or in
chunks, and does coding in the interview's own language agree with coding
its English translation? (docs/design/AI-CODING.md, section 7 and 9;
owner, 2026-10-30.)

For a folder of reviewed interviews (`..._CORRECTED.docx`) and their
translations (`..._TRANSLATED.docx`), every model codes every interview in
both versions and both ways (the whole interview in one call, or in chunks),
with the same prompt (prompts.PROMPT_VERSION) and the same study context,
through the one coding engine (coding.py) the run uses too.
English interviews have no translation: they are coded once, from their
corrected file, and left out of the language comparison.

The guarantees of coding.py hold: every quote is located in the real text
or rejected and counted, never fuzzy; the AI is its own coder in the .qdpx;
the prompts and settings go into every result.

What comes out, in the output folder (participant data: it holds quotes and
the interviews' text, so it stays beside the interviews, never in git):

  <model>.<mode>.qdpx       both versions of every interview, one AI coder;
                            for QualCoder or MAXQDA, to judge the themes
  coding-eval.csv           one row per model, mode and language: calls,
                            seconds, tokens, quotes proposed and rejected,
                            codes, coded passages, lines coded
  coding-eval-agreement.csv  every pair of runs on the same interviews: do
                            they code the same lines (Jaccard, Cohen's
                            kappa), and the same lines with matching themes
  coding-eval.json          the record: models, prompts, context, settings
  .results/                 each call's answer, so a stopped run (a used-up
                            API limit, Ctrl+C) goes on without paying twice

How runs are compared needs no model: the translation keeps every line's
timestamp, so a passage in either version maps to the same transcript lines.
Theme agreement matches each theme of one run to the theme of the other with
the most lines in common (best-match Jaccard, weighted by the theme's lines,
averaged both ways): themes are named in English in both languages, but
their names are not trusted to match.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from analysis import coding, prompts
from analysis.coding import (
    CHUNK_CHARS,
    MAX_CODES,
    MAX_THEMES,
    MODES,
    Coder,
    Run,
    Transcript,
    code_run,
    lines_by_code,
    merge_themes,
    read_transcript,
    run_row,
)
from audio_to_insight import llm, report, services

logger = logging.getLogger(__name__)

LANGUAGES = ("original", "english")
# The one name rule (report.py).
CORRECTED = report.CORRECTED
TRANSLATED = report.TRANSLATED


class EvalError(coding.CodingError):
    pass


def interviews(folder: Path) -> list[tuple[str, Transcript, Transcript | None]]:
    """(name, original, its English translation or None) for every reviewed
    interview in the folder. An English interview has no translation; one
    in another language without its translation is refused, so no model is
    compared on half the material."""
    found = []
    translated = {
        TRANSLATED.sub("", p.name).lower(): p
        for p in folder.iterdir()
        if TRANSLATED.search(p.name) and not p.name.startswith(("~$", "."))
    }
    for path in sorted(folder.iterdir()):
        if not CORRECTED.search(path.name) or path.name.startswith(("~$", ".")):
            continue
        name = CORRECTED.sub("", path.name)
        original = read_transcript(path, name, "original")
        if original.code == "en":
            found.append((name, original, None))
            continue
        twin = translated.get(name.lower())
        if twin is None:
            raise EvalError(
                f"{path.name} has no translation in the folder "
                f"({name}_TRANSLATED.docx): translate it first, or leave it out"
            )
        found.append((name, original, read_transcript(twin, name, "english")))
    if not found:
        raise EvalError(f"no ..._CORRECTED.docx in {folder}")
    return found


def _jaccard(a: set, b: set) -> float | None:
    union = a | b
    return round(len(a & b) / len(union), 3) if union else None


def _kappa(a: set, b: set, universe: set) -> float | None:
    """Cohen's kappa of "coded or not" per line."""
    n = len(universe)
    if not n:
        return None
    both = len(a & b)
    neither = n - len(a | b)
    observed = (both + neither) / n
    pa, pb = len(a) / n, len(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected >= 1:
        return None
    return round((observed - expected) / (1 - expected), 3)


def _best_match(a: dict[str, set], b: dict[str, set]) -> float | None:
    """Each theme of `a` against the theme of `b` it shares most lines
    with, weighted by its lines."""
    total = sum(len(lines) for lines in a.values())
    if not total or not b:
        return None
    score = sum(
        len(lines)
        * max(len(lines & other) / len(lines | other) for other in b.values())
        for lines in a.values()
        if lines
    )
    return score / total


def agreement(
    one: Run,
    other: Run,
    t_one: dict[str, Transcript],
    t_other: dict[str, Transcript],
    interviews_both: list[str],
) -> dict:
    """How far two runs code the same lines, and with matching themes, on
    the interviews they share."""
    universe = {
        (name, key) for name in interviews_both for key in t_one[name].keys if key
    }
    a = {
        c: {x for x in s if x[0] in interviews_both}
        for c, s in lines_by_code(one, t_one).items()
    }
    b = {
        c: {x for x in s if x[0] in interviews_both}
        for c, s in lines_by_code(other, t_other).items()
    }
    coded_a = set().union(*a.values()) if a else set()
    coded_b = set().union(*b.values()) if b else set()
    ab, ba = _best_match(a, b), _best_match(b, a)
    themes = round((ab + ba) / 2, 3) if ab is not None and ba is not None else None
    return {
        "run_a": one.label,
        "run_b": other.label,
        "interviews": len(interviews_both),
        "lines": len(universe),
        "coded_a": len(coded_a & universe),
        "coded_b": len(coded_b & universe),
        "lines_jaccard": _jaccard(coded_a & universe, coded_b & universe),
        "lines_kappa": _kappa(coded_a & universe, coded_b & universe, universe),
        "themes_best_match": themes,
    }


# The coding backends: every OpenAI-compatible service in
# config/services.yaml (DKFZ's API, Blablador, any other cleared there).
BACKENDS = services.remote()


def remote_client(model: str, backend: str = "dkfz"):
    """A model on one of those services, as the server names it, thinking
    off, checked before any text is sent."""
    if backend not in BACKENDS:
        raise EvalError(f"backend: use {' or '.join(BACKENDS)}")
    return coding.client_for(model, backend, allow_cloud=True)


def dkfz_client(model: str):
    return remote_client(model, "dkfz")


def write_qdpx_for(
    model: str,
    mode: str,
    runs: list[Run],
    transcripts: dict,
    out: Path,
    record: dict,
    reviewer: str,
) -> Path:
    """Both versions of every interview, one AI coder for this model and
    mode; the reviewer first (QualCoder's current coder after import)."""
    docs, codes = [], {}
    for run in runs:
        for name, t in transcripts[run.language].items():
            suffix = (
                "English" if run.language == "english" else f"original, {t.code or '?'}"
            )
            more, used = coding.documents(run, {name: t}, suffix)
            docs += more
            for code, definition in used.items():
                codes.setdefault(code, definition)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    return coding.write_project(
        out / f"{safe}.{mode}.qdpx",
        name=f"Coding evaluation: {model}, {mode}",
        coder=f"AI-{model}-{mode}",
        reviewer=reviewer,
        category=f"AI suggestions ({model}, {mode}, {prompts.PROMPT_VERSION})",
        docs=docs,
        codes=codes,
        note=(
            "Coding evaluation: AI themes to be judged by a person, not "
            "analysis results."
        ),
        record=record,
    )


def evaluate(
    folder: Path,
    models: list[str],
    out: Path,
    *,
    context: str,
    reviewer: str,
    modes: tuple[str, ...] = MODES,
    client_for=None,
) -> dict:
    """The whole evaluation. Returns the record (also written as JSON)."""
    found = interviews(folder)
    transcripts = {
        "original": {name: o for name, o, _ in found},
        # An English interview is its own English version.
        "english": {name: (e or o) for name, o, e in found},
    }
    translated = [name for name, _, e in found if e is not None]
    out.mkdir(parents=True, exist_ok=True)
    client_for = client_for or dkfz_client
    record = {
        "tool": "audio-to-insight coding evaluation",
        "prompt_version": prompts.PROMPT_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "context": context,
        "models": models,
        "modes": list(modes),
        "chunk_chars": CHUNK_CHARS,
        "max_themes": MAX_THEMES,
        "max_codes": MAX_CODES,
        "interviews": [
            {
                "name": name,
                "language": o.code,
                "original_sha256": o.sha256,
                "english_sha256": e.sha256 if e else None,
            }
            for name, o, e in found
        ],
    }
    runs: list[Run] = []
    stopped = None
    for model in models:
        client = client_for(model)
        record.setdefault("backends", {})[model] = client.base_url
        settings = getattr(client, "settings", None)
        record.setdefault("settings", {})[model] = settings() if settings else None
        # The model behind a Blablador alias, as the server reported it.
        record.setdefault("model_details", {})[model] = (
            getattr(client, "details", None) or None
        )
        coder = Coder(client, out / ".results", context)
        for mode in modes:
            for language in LANGUAGES:
                names = list(transcripts[language])
                if language == "english" and not translated:
                    continue
                run = Run(model, mode, language)
                logger.info("Coding: %s (%d interview(s))", run.label, len(names))
                try:
                    code_run(coder, run, [transcripts[language][n] for n in names])
                    merge_themes(coder, run)
                except (llm.RateLimited, llm.Unreachable) as exc:
                    stopped = f"stopped at {run.label}: {exc}"
                    logger.warning(
                        "%s. Type the same command again (after the reset, or "
                        "once the service can be reached): every answer so far "
                        "is kept.",
                        stopped,
                    )
                    break
                runs.append(run)
            if stopped:
                break
        if stopped:
            break

    rows = [run_row(r, transcripts[r.language]) for r in runs]
    pairs = []
    for a, b in combinations(runs, 2):
        same_language = a.language == b.language
        if not same_language and not (a.model == b.model and a.mode == b.mode):
            continue  # across languages only within one model and mode
        names = list(transcripts[a.language]) if same_language else translated
        if names:
            pairs.append(
                agreement(a, b, transcripts[a.language], transcripts[b.language], names)
            )
    record.update(stopped=stopped, runs=rows)
    for model in models:
        for mode in modes:
            these = [r for r in runs if r.model == model and r.mode == mode]
            if these:
                write_qdpx_for(model, mode, these, transcripts, out, record, reviewer)
    _csv(out / "coding-eval.csv", rows)
    _csv(out / "coding-eval-agreement.csv", pairs)
    (out / "coding-eval.json").write_text(
        json.dumps(
            record | {"agreement": pairs, "prompts": prompts.library()},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # The quotes that were not found: interview text, kept only here.
    (out / "rejected-quotes.json").write_text(
        json.dumps({r.label: r.rejected for r in runs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    coding.record_rows(rows, record, "coding evaluation")
    return record | {"agreement": pairs}


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="analysis.coding_eval", description=__doc__.split("\n\n")[0]
    )
    p.add_argument(
        "folder",
        type=Path,
        help="the ..._CORRECTED.docx files and their ..._TRANSLATED.docx",
    )
    p.add_argument(
        "--models",
        required=True,
        help="model IDs as the server names them, separated by spaces",
    )
    p.add_argument("--out", type=Path, default=None, help="default: FOLDER/coding-eval")
    p.add_argument(
        "--context", default="", help="one line about the study (the research question)"
    )
    p.add_argument(
        "--reviewer", default="Reviewer", help="your coder name in QualCoder"
    )
    p.add_argument("--modes", default=" ".join(MODES), help="whole, chunks, or both")
    p.add_argument(
        "--backend",
        default=None,
        choices=BACKENDS,
        help="dkfz (the DKFZ API) or blablador (Helmholtz Blablador at FZJ); "
        "default: this machine's choice at make setup, else dkfz",
    )
    args = p.parse_args(argv)
    chosen = services.default_backend()
    args.backend = args.backend or (chosen if chosen in BACKENDS else "dkfz")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    modes = tuple(m for m in args.modes.split() if m)
    if not modes or set(modes) - set(MODES):
        print(f"--modes: use {' and/or '.join(MODES)}", file=sys.stderr)
        return 2
    out = args.out or args.folder / "coding-eval"
    started = time.monotonic()
    try:
        record = evaluate(
            args.folder.expanduser(),
            args.models.split(),
            out.expanduser(),
            context=args.context.strip() or prompts.NO_CONTEXT,
            reviewer=args.reviewer,
            modes=modes,
            client_for=lambda model: remote_client(model, args.backend),
        )
    except (coding.CodingError, llm.LLMError) as exc:
        print(f"Not evaluated: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(
            "\nStopped (Ctrl+C). Every answer so far is kept; the same command goes on.",
            file=sys.stderr,
        )
        return 130
    print(
        f"Done in {time.monotonic() - started:.0f} s: {len(record['runs'])} run(s) in {out}"
    )
    for row in record["runs"]:
        print(
            f"  {row['model']} | {row['mode']} | {row['language']}: {row['codes']} codes, "
            f"{row['coded_passages']} passages, {row['quotes_rejected']} of "
            f"{row['quotes_proposed']} quotes rejected, {row['seconds']} s"
        )
    from audio_to_insight import notify

    if record.get("stopped"):
        print(f"Not finished: {record['stopped']}", file=sys.stderr)
        notify.send(
            f"{len(record['runs'])} run(s) done; stopped at the usage limit "
            "(the same command goes on)",
            subtitle="Coding evaluation",
        )
        return 3
    notify.send(
        f"{len(record['runs'])} run(s) done in {time.monotonic() - started:.0f} s",
        subtitle="Coding evaluation finished",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

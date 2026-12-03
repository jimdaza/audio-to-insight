"""The language-model services, from config/services.yaml (owner,
2026-10-31: what DKFZ's IT and Blablador decide must be changeable in one
place, quickly, by whoever maintains the code).

    python -m audio_to_insight.services            what the file says
    python -m audio_to_insight.services --check    and whether the services
                                                   agree (make services)
    python -m audio_to_insight.services --models   every model a service
                                                   offers (make models)
    python -m audio_to_insight.services --live     one short public text
                                                   through translation and
                                                   coding (make services LIVE=1)

The file is read once and checked here, so a mistake in it stops at the
first command with the line to fix, never halfway through a run. llm.py
(the one model client) and translate.py take every service fact from here;
nothing else names an address, a model or an alias.

Two types of service: `openai` (any OpenAI-compatible API: DKFZ's,
Blablador, or another the owner has cleared, recorded in `cleared`) and
`ollama` (a model on this Mac). Adding a service is an entry in the file,
no code.

The backend this machine uses for translation and coding, when config.yaml
names none: AUDIO_TO_INSIGHT_BACKEND in .env (make setup asks), else the
file's default_service. A deliberate choice made at setup, never a
fallback from one service to another.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from functools import cache
from pathlib import Path

import yaml

FILE = Path(__file__).resolve().parents[2] / "config" / "services.yaml"
BACKEND_VARIABLE = "AUDIO_TO_INSIGHT_BACKEND"
_NAME = re.compile(r"^[a-z][a-z0-9-]*$")
_KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")
_FIELDS = {
    "type",
    "label",
    "key_from",
    "cleared",
    "url",
    "key",
    "where",
    "translation_model",
    "coding_model",
    "name_prefix",
    "refused_aliases",
    "unknown_thinking",
    "limits",
    "key_refused",
}


class ServicesError(RuntimeError):
    pass


def _fail(problem: str) -> ServicesError:
    return ServicesError(
        f"{FILE}: {problem} (docs/MAINTENANCE.md says what each line means)"
    )


@cache
def catalog() -> dict:
    """The whole file, checked."""
    try:
        raw = yaml.safe_load(FILE.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise _fail(f"cannot be read: {exc}") from exc
    services = raw.get("services")
    if not isinstance(services, dict) or not services:
        raise _fail("services: must list the services")
    for name, entry in services.items():
        if not isinstance(entry, dict) or not _NAME.match(str(name)):
            raise _fail(
                f"services.{name}: a lower-case name (letters, digits, -) and a mapping"
            )
        unknown = set(entry) - _FIELDS
        if unknown:
            raise _fail(f"services.{name}: unknown field(s) {sorted(unknown)}")
        kind = entry.get("type")
        if kind not in ("openai", "ollama"):
            raise _fail(f"services.{name}.type: openai or ollama")
        url = str(entry.get("url") or "")
        if not re.match(r"https?://", url):
            raise _fail(f"services.{name}.url must be an http(s) address")
        if kind == "openai":
            if not url.startswith("https://"):
                raise _fail(f"services.{name}.url must be https (text leaves this Mac)")
            if not _KEY.match(str(entry.get("key") or "")):
                raise _fail(
                    f"services.{name}.key: the .env variable for its key, e.g. "
                    "MYSERVICE_API_KEY"
                )
            if not str(entry.get("cleared") or "").strip():
                raise _fail(
                    f"services.{name}.cleared: who cleared it for interview "
                    "transcripts, when, and why (the owner's decision first)"
                )
        if entry.get("unknown_thinking", "refuse") not in ("refuse", "model default"):
            raise _fail(f"services.{name}.unknown_thinking: refuse or model default")
        if not isinstance(entry.get("refused_aliases") or [], list):
            raise _fail(f"services.{name}.refused_aliases must be a list")
    local = [n for n, e in services.items() if e.get("type") == "ollama"]
    if local != ["ollama"]:
        raise _fail("services: exactly one service of type ollama, named ollama")
    keys = [e["key"] for e in services.values() if e.get("type") == "openai"]
    if len(keys) != len(set(keys)):
        raise _fail("services: every service needs its own key variable")
    if raw.get("default_service") not in services:
        raise _fail("default_service must be one of the services")
    if not services["ollama"]["url"].startswith(
        ("http://127.0.0.1", "http://localhost")
    ):
        raise _fail("services.ollama.url must be this Mac (127.0.0.1)")
    for key in ("not_chat", "server_asr"):
        patterns = raw.get(key)
        if not isinstance(patterns, list) or not patterns:
            raise _fail(f"{key} must be a list of patterns")
        for pattern in patterns:
            try:
                re.compile(str(pattern))
            except re.error as exc:
                raise _fail(
                    f"{key}: {pattern!r} is not a valid pattern ({exc})"
                ) from exc
    if not any("whisper" in str(p) for p in raw["server_asr"]):
        raise _fail("server_asr must keep whisper (no speech recognition on a server)")
    thinking = raw.get("thinking_off")
    if not isinstance(thinking, dict) or not all(
        isinstance(v, dict) for v in thinking.values()
    ):
        raise _fail("thinking_off must map a family to its request fields")
    throttle = raw.get("throttle") or {}
    for key in ("max_wait_seconds", "retries"):
        if not isinstance(throttle.get(key), int) or throttle[key] < 0:
            raise _fail(f"throttle.{key} must be a whole number")
    return raw


def names() -> tuple[str, ...]:
    """Every service, in the file's order."""
    return tuple(catalog()["services"])


def remote() -> tuple[str, ...]:
    """The OpenAI-compatible services: text leaves the machine, to a
    service the owner cleared (`cleared`)."""
    return tuple(n for n in names() if service(n)["type"] == "openai")


def service(name: str) -> dict:
    if name not in names():
        raise ServicesError(
            f"unknown service {name!r}; use {', '.join(names())} "
            "(config/services.yaml lists them)"
        )
    return catalog()["services"][name]


def field(name: str, key: str, default=""):
    value = service(name).get(key)
    return default if value is None else value


def urls() -> dict[str, str]:
    return {n: str(service(n)["url"]).rstrip("/") for n in names()}


def labels() -> dict[str, str]:
    return {n: str(field(n, "label", n)) for n in names()}


def key_variables() -> dict[str, str]:
    return {n: str(field(n, "key")) for n in names() if field(n, "key")}


LOCAL_MODEL_VARIABLE = "AUDIO_TO_INSIGHT_LOCAL_MODEL"


def translation_model(name: str) -> str:
    """The service's translation model; for Ollama, the model this Mac
    named at make setup (AUDIO_TO_INSIGHT_LOCAL_MODEL in .env), until a
    local model is chosen for every Mac (services.yaml)."""
    model = str(field(name, "translation_model"))
    if not model and name == "ollama":
        model = os.environ.get(LOCAL_MODEL_VARIABLE, "").strip()
    return model


def coding_model(name: str) -> str:
    model = str(field(name, "coding_model"))
    if not model and name == "ollama":
        model = os.environ.get(LOCAL_MODEL_VARIABLE, "").strip()
    return model


def strict_thinking(name: str) -> bool:
    """A model with no known switch is refused (True), or keeps its own
    default (False)."""
    return field(name, "unknown_thinking", "refuse") == "refuse"


def thinking_off() -> tuple[tuple[str, dict], ...]:
    return tuple((str(k), dict(v)) for k, v in catalog()["thinking_off"].items())


def pattern(key: str) -> re.Pattern:
    return re.compile("|".join(str(p) for p in catalog()[key]), re.IGNORECASE)


def throttle() -> tuple[int, int]:
    t = catalog()["throttle"]
    return int(t["max_wait_seconds"]), int(t["retries"])


def default_backend() -> str:
    """The backend for translation and coding when config.yaml names none:
    the one chosen at setup (.env), else the file's default_service."""
    chosen = (
        (os.environ.get(BACKEND_VARIABLE) or catalog()["default_service"])
        .strip()
        .lower()
    )
    if chosen not in names():
        raise ServicesError(
            f"{BACKEND_VARIABLE}={chosen!r} in .env: use {', '.join(names())} "
            "(make setup asks)"
        )
    return chosen


# -- make services -----------------------------------------------------------------


def describe() -> list[str]:
    out = [f"Services ({FILE}):"]
    chosen = default_backend()
    for name in names():
        s = service(name)
        mark = "  (this machine's choice)" if name == chosen else ""
        out.append(f"  {s.get('label', name)} [{name}]{mark}")
        out.append(f"    address      {s['url']}  ({s.get('where', '')})")
        if s.get("key"):
            have = "set" if os.environ.get(s["key"]) else "not set"
            out.append(f"    key          {s['key']} in .env: {have}")
        out.append(
            f"    translation  {s.get('translation_model') or '(named when used)'}"
        )
        out.append(f"    coding       {s.get('coding_model') or '(none chosen yet)'}")
        if s.get("refused_aliases"):
            out.append(f"    refused      {', '.join(s['refused_aliases'])}")
        if s.get("limits"):
            out.append(f"    limits       {s['limits']}")
    return out


def check(name: str) -> list[tuple[str, str]]:
    """(tag, line) for one remote service: the key works and the models the
    pipeline names are offered (with the model behind an alias). Tags: ok,
    FAIL (to fix), warn (not reachable from this network), -- (no key).
    Sends no interview text."""
    from audio_to_insight import llm

    label = labels()[name]
    variable = field(name, "key")
    if not variable or not os.environ.get(variable):
        return [("--", f"{label}: no {variable} in .env, not checked")]
    lines: list[tuple[str, str]] = []
    for role, model in (
        ("translation", translation_model(name)),
        ("coding", coding_model(name)),
    ):
        if not model:
            continue
        try:
            client = llm.Client(model=model, backend=name, allow_cloud=True)
            client.check_model()
        except llm.ModelMissing as exc:
            lines.append(
                ("FAIL", f"{label}: {role} model: {exc} (config/services.yaml)")
            )
            continue
        except llm.LLMError as exc:
            if llm.unreachable(exc) or llm.timed_out(exc):
                where = field(name, "where")
                lines.append(("warn", f"{label}: not reachable from here ({where})"))
            else:
                lines.append(("FAIL", f"{label}: {exc}"))
            break
        serves = client.details.get("serves")
        lines.append(
            (
                "ok",
                f"{label}: the key works; it offers the {role} model {model}"
                + (f" (behind it: {serves})" if serves else ""),
            )
        )
    return lines or [("--", f"{label}: no model to check")]


def verdict(name: str, model: str, root: str | None = None) -> str:
    """What the pipeline makes of one offered model: in use, usable, or
    refused and why (the client's own checks, so the two cannot differ)."""
    from audio_to_insight import llm

    roles = [
        role
        for role, chosen in (
            ("translation", translation_model(name)),
            ("coding", coding_model(name)),
        )
        if chosen == model
    ]
    if field(name, "type") == "ollama":
        if "cloud" in model.lower():
            return "refused: runs in Ollama's cloud"
        return "in use: " + ", ".join(roles) if roles else "usable"
    problem = llm.name_problem(model, name)
    if problem:
        return f"refused: {problem}"
    try:
        llm.no_thinking(root or model)
    except llm.LLMError:
        if strict_thinking(name):
            return "refused: thinks, no known way to switch it off"
        if roles:
            return "in use: " + ", ".join(roles) + " (thinking: the model's default)"
        return "usable (thinking: the model's default)"
    return "in use: " + ", ".join(roles) if roles else "usable"


def models(name: str) -> list[str]:
    """Every model the service offers, with the verdict (make models).
    Sends no interview text."""
    from audio_to_insight import llm

    label = labels()[name]
    variable = field(name, "key")
    if variable and not os.environ.get(variable):
        return [f"{label}: no {variable} in .env (make setup)"]
    try:
        client = llm.Client(model="", backend=name, allow_cloud=True, listing=True)
        entries = client.offered()
    except llm.LLMError as exc:
        return [f"{label}: {exc} ({field(name, 'where')})"]
    out = [f"{label}: {len(entries)} model(s)"]
    rows = []
    for entry in sorted(entries, key=lambda e: str(e.get("id"))):
        model = str(entry.get("id"))
        root = entry.get("root")
        root = str(root) if root and root != model else None
        behind = f"  behind it: {root}" if root else ""
        context = entry.get("max_model_len")
        tokens = f"  {int(context):,} tokens" if isinstance(context, int) else ""
        rows.append((verdict(name, model, root), model, behind + tokens))
    order = {"in use": 0, "usable": 1, "refused": 2}
    rows.sort(key=lambda r: order.get(r[0].split(":")[0].split(" (")[0], 3))
    width = max((len(r[1]) for r in rows), default=0)
    out += [f"  {model:<{width}}  {what}{more}" for what, model, more in rows]
    out.append(
        "To use another: one command MODEL=...; this computer translation: "
        "{model: ...} in config.yaml; every computer: config/services.yaml."
    )
    return out


# The live check's text: an invented exchange, no interview and no person,
# in German, so translation has something to do. Lines as the coding engine
# reads a transcript (timestamp, speaker, text).
LIVE_LINES = [
    (
        "[00:00:01 - 00:00:05] SPEAKER_00:",
        "Wie lange wohnen Sie schon in dieser Stadt?",
    ),
    (
        "[00:00:05 - 00:00:12] SPEAKER_01:",
        (
            "Seit drei Jahren. Am Anfang war es schwer, aber meine Nachbarn "
            "haben mir viel geholfen."
        ),
    ),
    (
        "[00:00:12 - 00:00:18] SPEAKER_01:",
        "Jetzt arbeite ich in einer Klinik und habe zwei Kinder.",
    ),
]


def live(name: str) -> list[tuple[str, str]]:
    """The service as a run uses it, on public text: one translation window
    and one coding call, each answer checked as the run checks it (every
    line back, the line checks, quotes found in the text). Catches what a
    model list cannot: a refused answer format, a thinking switch the
    server no longer takes, a model that answers badly."""
    import time

    from analysis import coding, prompts, quotes
    from audio_to_insight import llm, translate

    label = labels()[name]
    variable = field(name, "key")
    if variable and not os.environ.get(variable):
        return [("--", f"{label}: no {variable} in .env, not tried")]
    out: list[tuple[str, str]] = []
    model = translation_model(name)
    if not model:
        return [("--", f"{label}: no translation model to try (config/services.yaml)")]
    texts = [t for _, t in LIVE_LINES]
    try:
        backend = translate.backend_for(model, False, translate.PROMPT_VERSION, name)
        backend.check_model()
        started = time.monotonic()
        _, answer = backend.translate("de", [], texts)
        seconds = time.monotonic() - started
        problems = [
            translate.check_line(t, a) for t, a in zip(texts, answer, strict=True)
        ]
        bad = [p for p in problems if p]
        verdict = (
            f"; {len(bad)} of {len(texts)} lines failed a check: {bad[0]}"
            if bad
            else ", every line back and checked"
        )
        out.append(
            (
                "FAIL" if bad else "ok",
                f"{label}: translation with {model} answered in {seconds:.0f} s"
                + verdict,
            )
        )
    except (translate.TranslationError, llm.LLMError) as exc:
        return [("FAIL", f"{label}: translation with {model}: {exc}")]
    coder = coding_model(name) or model
    text = "\n".join(f"{p} {t}" for p, t in LIVE_LINES) + "\n"
    try:
        client = coding.client_for(coder, name, allow_cloud=name != "ollama")
        started = time.monotonic()
        answer = client.chat_json(
            prompts.SYSTEM.format(language="German", context="a check of the service"),
            prompts.CODE.format(
                part="excerpt of an interview", max_themes=3, text=text
            ),
            prompts.SCHEMA,
        )
        seconds = time.monotonic() - started
        _summary, themes = coding.candidates_from_answer(answer)
        said = [q for t in themes for q in t["quotes"]]
        found = sum(1 for q in said if quotes.locate(q, text))
        tag = "ok" if themes and found else "FAIL"
        out.append(
            (
                tag,
                (
                    f"{label}: coding with {coder} answered in {seconds:.0f} s: "
                    f"{len(themes)} theme(s), {found} of {len(said)} quote(s) "
                    "found in the text"
                ),
            )
        )
    except (coding.CodingError, llm.LLMError) as exc:
        out.append(("FAIL", f"{label}: coding with {coder}: {exc}"))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="audio_to_insight.services")
    p.add_argument(
        "--check", action="store_true", help="ask each service with a key (no text)"
    )
    p.add_argument(
        "--models",
        action="store_true",
        help="every model a service offers (this computer's, or --only)",
    )
    p.add_argument("--only", help="one service, by its name in services.yaml")
    p.add_argument(
        "--brief", action="store_true", help="without the description (make doctor)"
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="also send one short public text through translation and coding",
    )
    args = p.parse_args(argv)
    try:
        if args.only:
            service(args.only)  # a name in the file
        if args.models:
            print("\n".join(models(args.only or default_backend())))
            return 0
        if not args.brief:
            print("\n".join(describe()))
        if not (args.check or args.live):
            return 0
        failed = False
        for name in [args.only] if args.only else remote():
            for tag, line in check(name):
                print(f"  {tag:<4}  {line}")
                failed |= tag == "FAIL"
        if args.live:
            print("Live check (an invented German exchange; no interview text):")
            names = [args.only] if args.only else list(remote())
            chosen = default_backend()
            if chosen == "ollama" and chosen not in names:
                names.append(chosen)
            for name in names:
                for tag, line in live(name):
                    print(f"  {tag:<4}  {line}")
                    failed |= tag == "FAIL"
        return 1 if failed else 0
    except ServicesError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

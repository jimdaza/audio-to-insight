"""AI coding in the run (docs/design/AI-CODING.md, approved 2026-10-21;
built 2026-10-31).

After a project's translations, every translated transcript
(Translated/..._TRANSLATED.docx) and every corrected English one (a
Working_On ..._CORRECTED.docx that translation found to be English: it needs
no translation) gets a first, inductive coding pass, once per model, prompt
and mode, through the one coding engine (src/analysis/coding.py: the
prompt coding-1, quotes located in the real text or rejected, never fuzzy).
Each transcript's coding is kept in Analysis/AI_Coding/.results/, so a new
transcript costs only its own calls; whenever one was added, the themes of
all of them are merged in one call and Analysis/AI_Coding/ gets a new
AI_coding_<date>.qdpx (never over an earlier one): the reviewer first, the
AI as its own coder.

As for every piece of work in a project (jobs.run): a lock note and, after a
failure, a failure note in Processing/_coding/; three failures wait for a
person. A used-up API limit or a backend that cannot be reached stops coding
for the rest of the run without blaming a file. No model in config.yaml
(`coding: {model: ...}`, chosen with make coding-eval) means "coding not
configured" in the run report, never an error. Never writes to Working_On,
Translated or Recordings; never fails the run. One row of numbers per
transcript in state/coding.jsonl.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from audio_to_insight import (
    jobs,
    llm,
    nextcloud,
    report,
    services,
    state,
    translate_step,
)
from audio_to_insight.config import Config, Project

logger = logging.getLogger(__name__)

FOLDER = "_coding"  # in Processing/: the lock and failure notes
RESULTS = ".results"  # in Analysis/AI_Coding/: one coding per transcript
REMOTE = services.remote()  # the cleared services (config/services.yaml)
NO_MODEL = (
    "coding not configured: no coding model (coding: {model: ...} in "
    "config.yaml, or coding_model in config/services.yaml; make coding-eval "
    "helps to choose one)"
)


@dataclass
class Outcome:
    """What the coding step did in one project, for the run report."""

    coded: list[tuple[str, int]] = field(default_factory=list)  # path, passages
    failed: list[tuple[str, str]] = field(default_factory=list)
    attention: list[tuple[str, str]] = field(default_factory=list)
    qdpx: str | None = None  # the new project file, if one was written
    note: str | None = None


class _Run:
    client: object = None
    stopped: str | None = None


_RUN = _Run()


def start() -> None:
    """A new run: nothing remembered from the last one."""
    _RUN.client = None
    _RUN.stopped = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def result_name(interview: str, config: Config) -> str:
    """One coding per transcript, model, prompt and mode."""
    from analysis import prompts

    cfg = config.coding
    return f"{interview}.{_safe(cfg.model)}.{prompts.PROMPT_VERSION}.{cfg.mode}.json"


def not_configured(backend: str) -> str:
    return (
        f"coding not configured: no {llm.KEY_VARIABLES[backend]} in .env "
        "(make setup adds it; on the VM: sudo scripts/vm.sh setup)"
    )


def documents(project: Project, folders=None) -> list[tuple[str, str, str]]:
    """(folder role, path in it, interview name) of what can be coded: the
    translations, and the corrected files translation found to be English
    (verified by their SHA-1 after download). `folders`: the run's one
    listing (jobs.ReviewFolders), else read here."""
    if folders is None:
        folders = jobs.ReviewFolders.read(project)
        if folders is None:
            return []
    translated = folders.translated
    working = folders.working_paths
    found, seen = [], set()
    for path in translated:
        name = path.rsplit("/", 1)[-1]
        if "/" in path or not report.TRANSLATED.search(name) or name.startswith("~$"):
            continue  # named by the rule, flat in Translated/ (the report says so)
        interview = report.TRANSLATED.sub("", name)
        found.append(("translated", path, interview))
        seen.add(interview.lower())
    english = _english_names()
    for path in working:
        name = path.rsplit("/", 1)[-1]
        if not report.CORRECTED.search(name) or name.startswith("~$"):
            continue
        interview = report.CORRECTED.sub("", name)
        if interview.lower() in seen or report.translated_name(name) not in english:
            continue
        found.append(("working_on", path, interview))
        seen.add(interview.lower())
    return found


def _english_names() -> set[str]:
    """Translation names of corrected files found to be English before
    (state/translation.jsonl), to be confirmed by SHA-1."""
    from audio_to_insight import translate
    from audio_to_insight.config import state_path

    names = set()
    try:
        lines = (state_path() / translate.LOG_NAME).read_text().splitlines()
    except OSError:
        return names
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("outcome") == "english" and row.get("source_file"):
            names.add(report.translated_name(row["source_file"]))
    return names


def _client(config: Config):
    """One client per run, the model checked before any text is sent."""
    if _RUN.client is None:
        from analysis import coding

        cfg = config.coding
        _RUN.client = coding.client_for(
            cfg.model, cfg.backend, allow_cloud=cfg.backend in REMOTE
        )
    return _RUN.client


def _context(config: Config, project: Project) -> str:
    from analysis import prompts

    return project.coding_context or config.coding.context or prompts.NO_CONTEXT


def run_project(
    config: Config, project: Project, dry_run: bool = False, folders=jobs.UNREAD
) -> Outcome:
    """Code what is waiting in one project. Never raises, except a
    ReadOnlyViolation (a bug) and Ctrl+C. `folders`: the run's one listing
    (jobs.ReviewFolders), else read here."""
    outcome = Outcome()
    cfg = config.coding
    if not cfg.enabled:
        return outcome
    if _RUN.stopped:
        outcome.note = _RUN.stopped
        return outcome
    results_remote = project.path("ai_coding", RESULTS)
    try:
        if folders is jobs.UNREAD:
            folders = jobs.ReviewFolders.read(project)
        if folders is None:
            return outcome  # created by the first real run (check_layout)
        docs = documents(project, folders)
        if not docs:
            return outcome
        done = set()
        if nextcloud.dir_readable(results_remote):
            done = {
                e["Path"].rsplit("/", 1)[-1]
                for e in nextcloud.list_recordings(results_remote)
            }
    except nextcloud.NextcloudError as exc:
        logger.warning("%s: coding skipped: %s", project.name, exc)
        return outcome
    if not cfg.model:
        outcome.note = NO_MODEL
        return outcome
    key = llm.KEY_VARIABLES.get(cfg.backend)
    if key and not os.environ.get(key):
        outcome.note = not_configured(cfg.backend)
        return outcome
    todo = [d for d in docs if result_name(d[2], config) not in done]
    if not todo:
        return outcome
    if dry_run:
        for role, path, _ in todo:
            logger.info(
                "[dry-run] %s: would code %s/%s with %s",
                project.name,
                project.folders[role].rsplit("/", 1)[-1],
                path,
                cfg.model,
            )
        return outcome
    # Once per run: can the backend be reached, and does it offer the model?
    try:
        _client(config)
    except llm.RateLimited as exc:
        _RUN.stopped = f"coding stopped for this run: {exc}"
    except llm.LLMError as exc:
        _RUN.stopped = f"coding skipped this run: {exc}"
    if _RUN.stopped:
        logger.warning("%s: %s", project.name, _RUN.stopped)
        outcome.note = _RUN.stopped
        return outcome
    for role, path, interview in todo:
        if _RUN.stopped:
            break
        what = f"{project.folders[role].rsplit('/', 1)[-1]}/{path}"
        result = jobs.run(
            config,
            project,
            FOLDER,
            result_name(interview, config),
            what,
            lambda work, r=role, p=path, i=interview: _code_one(
                config, project, r, p, i, work, outcome
            ),
        )
        if result.status == jobs.ATTENTION:
            outcome.attention.append((what, result.why))
        elif result.status == jobs.FAILED:
            outcome.failed.append((what, result.why))
    if _RUN.stopped:
        outcome.note = _RUN.stopped
    if outcome.coded:
        jobs.run(
            config,
            project,
            FOLDER,
            f"project.{_safe(cfg.model)}",
            "the AI coding project file",
            lambda work: _write_project(config, project, work, outcome),
        )
    return outcome


def _stop(exc: Exception) -> bool:
    """A used-up limit, or the connection went: not the file's fault."""
    if isinstance(exc, llm.RateLimited) or llm.unreachable(exc):
        _RUN.stopped = f"coding stopped for this run: {exc}"
        logger.warning("%s", _RUN.stopped)
        return True
    return False


def _code_one(
    config, project, role, path, interview, work: Path, outcome
) -> str | None:
    """Download, code, keep the coding in Nextcloud. Returns why it failed."""
    from analysis import coding, prompts

    cfg = config.coding
    try:
        local = nextcloud.download(project.path(role, path), work / "in")
    except nextcloud.NextcloudError as exc:
        return f"download failed: {state.short_error(str(exc))}"
    english_sha1s, _named = translate_step._english_before()
    if role == "working_on" and state.sha1_of(local) not in english_sha1s:
        logger.info(
            "%s: Working_On/%s is not the English file seen before", project.name, path
        )
        return None  # named like an English one, but another file: not coded
    language = "english" if role == "translated" else "original"
    try:
        transcript = coding.read_transcript(local, interview, language)
    except coding.CodingError as exc:
        return state.short_error(str(exc))
    client = _client(config)
    one = coding.Run(cfg.model, cfg.mode, language)
    coder = coding.Coder(client, work / "answers", _context(config, project))
    try:
        coding.code_run(coder, one, [transcript])
    except llm.LLMError as exc:  # a used-up limit or a lost connection (only those)
        _stop(exc)
        return None
    if one.failed:
        # Coding is complete or not kept: tried again next run.
        return f"{one.failed} model call(s) failed (the log says why)"
    row = coding.run_row(one, {interview: transcript})
    record = {
        "created": _now().isoformat(timespec="seconds"),
        "prompt_version": prompts.PROMPT_VERSION,
        "context": _context(config, project),
        "project": project.name,
    }
    kept = {
        "interview": interview,
        "source": f"{project.folders[role]}/{path}",
        "language": transcript.code,
        "sha256": transcript.sha256,
        "text": transcript.text,
        "model": cfg.model,
        "mode": cfg.mode,
        "prompt_version": prompts.PROMPT_VERSION,
        "client": client.settings() if hasattr(client, "settings") else None,
        "model_details": getattr(client, "details", None) or None,
        "context": _context(config, project),
        "coded_at": record["created"],
        "summaries": one.summaries.get(interview, []),
        "candidates": one.candidates,
        "found": [[c, s, e] for _, c, s, e in one.found],
        "rejected": one.rejected,
        "row": row,
    }
    name = result_name(interview, config)
    out = work / "out" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        nextcloud.upload_file(
            out, f"{project.path('ai_coding', RESULTS)}/{name}", overwrite=False
        )
    except nextcloud.NextcloudError as exc:
        return f"coded, but the upload failed: {state.short_error(str(exc))}"
    coding.record_rows([row], record, "run")
    outcome.coded.append(
        (f"{project.folders[role].rsplit('/', 1)[-1]}/{path}", len(one.found))
    )
    logger.info(
        "%s: coded %s: %d passages, %d of %d quotes rejected",
        project.name,
        path,
        len(one.found),
        len(one.rejected),
        one.quotes_proposed,
    )
    return None


def _write_project(config, project, work: Path, outcome) -> str | None:
    """Every transcript's coding with this model, prompt and mode, merged
    into one codebook (one call) and written as a new .qdpx."""
    from analysis import coding, prompts

    cfg = config.coding
    results_remote = project.path("ai_coding", RESULTS)
    suffix = result_name("", config)  # ".<model>.<prompt>.<mode>.json"
    try:
        names = sorted(
            e["Path"].rsplit("/", 1)[-1]
            for e in nextcloud.list_recordings(results_remote)
            if e["Path"].endswith(suffix)
        )
        kept = []
        for name in names:
            local = nextcloud.download(f"{results_remote}/{name}", work / "results")
            kept.append(json.loads(local.read_text(encoding="utf-8")))
    except (nextcloud.NextcloudError, ValueError) as exc:
        return f"the project file was not written: {state.short_error(str(exc))}"
    combined = coding.Run(cfg.model, cfg.mode, "project")
    transcripts = {}
    for item in kept:
        interview = item["interview"]
        transcripts[interview] = coding.Transcript(
            interview=interview,
            language=item.get("language") or "",
            code=item.get("language"),
            path=Path(item.get("source", interview)),
            text=item["text"],
            keys=[],
            line_starts=[],
            sha256=item.get("sha256", ""),
        )
        combined.summaries[interview] = item.get("summaries", [])
        for cand, definition in (item.get("candidates") or {}).items():
            combined.candidates.setdefault(cand, definition)
        combined.found += [(interview, c, s, e) for c, s, e in item.get("found", [])]
    coder = coding.Coder(_client(config), work / "merge", _context(config, project))
    try:
        coding.merge_themes(coder, combined)
    except llm.LLMError as exc:  # a used-up limit or a lost connection: names kept
        logger.warning("%s: themes not merged: %s", project.name, exc)
    docs, codes = coding.documents(combined, transcripts)
    when = _now()
    filename = f"AI_coding_{when:%Y-%m-%d_%H%M}.qdpx"
    record = {
        "tool": "audio-to-insight AI coding in the run",
        "prompt_version": prompts.PROMPT_VERSION,
        "created": when.isoformat(timespec="seconds"),
        "model": cfg.model,
        "backend": cfg.backend,
        "mode": cfg.mode,
        "context": _context(config, project),
        "git_sha": os.environ.get("AUDIO_TO_INSIGHT_GIT_SHA"),
        "documents": [
            {"name": n, "language": t.code, "sha256": t.sha256}
            for n, t in transcripts.items()
        ],
        "codes": len(codes),
        "coded_passages": len(combined.found),
    }
    path = coding.write_project(
        work / filename,
        name=f"{project.name}: AI coding",
        coder=f"AI-{cfg.model}",
        reviewer=cfg.reviewer,
        category=f"AI suggestions ({cfg.model}, {prompts.PROMPT_VERSION})",
        docs=docs,
        codes=codes,
        note=(
            "AI coding pass, made by the pipeline: first-pass inductive "
            "themes, to be reviewed by a person. Not analysis results."
        ),
        record=record,
    )
    try:
        nextcloud.upload_file(
            path, project.path("ai_coding", filename), overwrite=False
        )
    except nextcloud.NextcloudError as exc:
        return f"the project file was not uploaded: {state.short_error(str(exc))}"
    outcome.qdpx = filename
    logger.info(
        "%s: Analysis/AI_Coding/%s: %d transcripts, %d codes",
        project.name,
        filename,
        len(transcripts),
        len(codes),
    )
    return None

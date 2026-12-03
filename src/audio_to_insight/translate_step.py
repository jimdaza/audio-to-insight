"""Translation in the run: step 2 of docs/design/TRANSLATION.md (approved
2026-10-21, revised 2026-10-27).

After a project's recordings, every reviewed transcript in Working_On (a
DOCX renamed `..._CORRECTED.docx`: the rename is the de-identification
control) that has no translation yet is translated through DKFZ's API and
saved flat in Translated/ as `..._TRANSLATED.docx`. The same on a Mac and on
the Linux VM, with the same key (DKFZ_API_KEY in .env).

What it never does: write to Working_On or Recordings (only reads them),
replace a file in Translated/ (uploaded with --ignore-existing), translate
an unreviewed file or AI_Backup, send anything but the transcript's lines
(translate.py: timestamps and speaker labels stay with the code), or fail a
run: a translation problem is logged, noted and tried again next run.

As for recordings (jobs.run, shared with coding): a lock note in
Processing/_translation/ so two machines never translate the same file; a
failure note there after a failed try, and after state.MAX_ATTEMPTS failures
the file waits for a person (the run report says so). A used-up API limit stops translating for the rest of the
run; English sources are skipped, and remembered in state/translation.jsonl
so they are not sent again. One row per file in state/translation.jsonl.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from audio_to_insight import jobs, llm, nextcloud, report, state, translate
from audio_to_insight.config import Config, Project

logger = logging.getLogger(__name__)

FOLDER = "_translation"  # in Processing/: the lock and failure notes


NO_LOCAL_MODEL = (
    "translation not configured: no model in Ollama named for this Mac "
    "(make setup asks, or translation: {model: ...} in config.yaml)"
)


def no_model(backend: str) -> str:
    """The report's line when the service has no translation model."""
    if backend == "ollama":
        return NO_LOCAL_MODEL
    return (
        f"translation not configured: no model for the {llm.LABELS[backend]} "
        "(translation_model in config/services.yaml, or translation: {model: "
        "...} in config.yaml; make models lists them)"
    )


def not_configured(backend: str) -> str:
    """The run report's line when the backend's key is missing."""
    return (
        f"translation not configured: no {llm.KEY_VARIABLES[backend]} in .env "
        "(make setup adds it; on the VM: sudo scripts/vm.sh setup)"
    )


@dataclass
class Outcome:
    """What the translation step did in one project, for the run report."""

    translated: list[tuple[str, int]] = field(default_factory=list)  # path, flagged
    failed: list[tuple[str, str]] = field(default_factory=list)  # path, why
    attention: list[tuple[str, str]] = field(default_factory=list)  # path, why
    english: list[str] = field(default_factory=list)
    # Reviewed files whose words are exactly the machine transcript's: sent
    # on as asked, with a note (owner, 2026-11-01: a reviewer may leave a
    # good transcript as it is; a note, never a stop).
    unchanged: list[str] = field(default_factory=list)
    note: str | None = None  # not configured, limit reached, ...


class _Run:
    """Per run: one backend (translate_file checks the model at each file),
    the limit once (reset by start())."""

    backend: translate.Backend | None = None
    stopped: str | None = None


_RUN = _Run()


def start() -> None:
    """A new run: nothing remembered from the last one."""
    _RUN.backend = None
    _RUN.stopped = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _name(working_path: str) -> str:
    return working_path.rsplit("/", 1)[-1]


def translated_name(working_path: str) -> str:
    """The run report's rule (report.CORRECTED), so the two always agree:
    `REC001_transcript_CORRECTED.docx` -> `REC001_transcript_TRANSLATED.docx`."""
    return report.translated_name(_name(working_path))


def candidates(
    working_paths: list[str], translated_paths: list[str]
) -> tuple[list[str], list[str]]:
    """(reviewed files without a translation, ones refused because two would
    get the same translation name). Word's own lock files are not files."""
    missing, _misnamed = report.translation_check(working_paths, translated_paths)
    clashing = set(report.translation_clashes(working_paths))
    return [p for p in missing if p not in clashing], sorted(clashing)


def _english_before() -> tuple[set[str], set[tuple[str, int]]]:
    """Reviewed files found to be English on this machine before
    (state/translation.jsonl), never sent again: their SHA-1s, and their
    (name, size), so a file seen before is known from the listing alone,
    with no download and no lock note in every run."""
    from audio_to_insight.config import state_path

    sha1s: set[str] = set()
    named: set[tuple[str, int]] = set()
    try:
        lines = (state_path() / translate.LOG_NAME).read_text().splitlines()
    except OSError:
        return sha1s, named
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("outcome") != "english":
            continue
        if row.get("source_sha1"):
            sha1s.add(row["source_sha1"])
        if row.get("source_file") and isinstance(row.get("source_bytes"), int):
            named.add((row["source_file"], row["source_bytes"]))
    return sha1s, named


def unchanged(project: Project, path: str, source: Path, work: Path) -> bool:
    """True when a reviewed file holds exactly the words of the machine
    transcript it came from (AI_Backup, the same recording folder; case,
    punctuation and spacing ignored, as for WER): renamed _CORRECTED with no
    correction and no study code in place of a name. Never a reason to
    hold the file back, and never an error: anything unclear is False."""
    from audio_to_insight import wer

    if "/" not in path:
        return False
    folder = path.rsplit("/", 1)[0]
    try:
        listed = nextcloud.list_recordings(project.path("ai_backup", folder))
        found = wer.pairs(
            [{"Path": path}], [{"Path": f"{folder}/{e['Path']}"} for e in listed]
        )
        machines = sorted({p["machine"] for p in found if p["machine"]})
        reviewed = wer.normalize(wer.transcript_text(source)[0])
        if not reviewed:
            return False
        for i, machine in enumerate(machines):
            copy = nextcloud.download(
                project.path("ai_backup", machine), work / f"machine{i}"
            )
            if wer.normalize(wer.transcript_text(copy)[0]) == reviewed:
                return True
    except Exception as exc:  # noqa: BLE001 - a note, never a failure
        logger.debug("%s: no comparison for %s: %s", project.name, path, exc)
    return False


def _source_name(path: str) -> str:
    """The name a reviewed file gets in the work folder (and its row):
    the report's spelling, ..._CORRECTED.docx."""
    return translated_name(path).replace("_TRANSLATED.docx", "_CORRECTED.docx")


def _backend(config: Config) -> translate.Backend:
    if _RUN.backend is None:
        tr = config.translation
        _RUN.backend = translate.backend_for(
            tr.model, False, tr.prompt, tr.backend, tr.window
        )
    return _RUN.backend


def _unreachable(exc: Exception) -> bool:
    """The connection to the backend went (network, Ollama stopped), as
    opposed to a problem with the file. A model that keeps timing out on a
    file does count against it: three failures, then a person decides."""
    return llm.unreachable(exc)


def run_project(
    config: Config, project: Project, dry_run: bool = False, folders=jobs.UNREAD
) -> Outcome:
    """Translate what is waiting in one project. Never raises, except a
    ReadOnlyViolation (a bug) and Ctrl+C. `folders`: the run's one listing
    (jobs.ReviewFolders), else read here."""
    outcome = Outcome()
    if not config.translation.enabled:
        return outcome
    if _RUN.stopped:
        outcome.note = _RUN.stopped
        return outcome
    try:
        if folders is jobs.UNREAD:
            folders = jobs.ReviewFolders.read(project)
        if folders is None:
            return outcome  # created by the first real run (check_layout)
        working = folders.working_paths
        sizes = {e["Path"]: e.get("Size") for e in folders.working}
        translated = list(folders.translated)
    except nextcloud.NextcloudError as exc:
        logger.warning("%s: translation skipped: %s", project.name, exc)
        return outcome
    todo, _clashing = candidates(working, translated)  # clashes: in the report
    english, english_named = _english_before()
    # English files checked before: known by name and size, never fetched
    # again (and never listed as waiting for a translation).
    known = [p for p in todo if (_source_name(p), sizes.get(p)) in english_named]
    outcome.english.extend(known)
    todo = [p for p in todo if p not in known]
    if not todo:
        return outcome
    key = llm.KEY_VARIABLES.get(config.translation.backend)
    if not config.translation.model:
        note = no_model(config.translation.backend)
        logger.info("%s: %d to translate; %s", project.name, len(todo), note)
        outcome.note = note
        return outcome
    if key and not os.environ.get(key):
        note = not_configured(config.translation.backend)
        logger.info("%s: %d to translate; %s", project.name, len(todo), note)
        outcome.note = note
        return outcome
    if dry_run:
        for path in todo:
            logger.info(
                "[dry-run] %s: would translate Working_On/%s -> Translated/%s",
                project.name,
                path,
                translated_name(path),
            )
        return outcome
    # Once per run: can the backend be reached at all? Outside DKFZ's
    # network (the Mac at home, hourly) it cannot, and that is no file's
    # fault: one line in the report, no failure notes, the next run tries.
    try:
        check = getattr(_backend(config), "check_model", None)
        if check is not None:
            check()
    except translate.QuotaReached as exc:
        _RUN.stopped = f"translation stopped for this run: {exc}"
    except translate.TranslationError as exc:
        _RUN.stopped = f"translation skipped this run: {exc}"
    if _RUN.stopped:
        logger.warning("%s: %s", project.name, _RUN.stopped)
        outcome.note = _RUN.stopped
        return outcome
    for path in todo:
        if _RUN.stopped:
            outcome.note = _RUN.stopped
            break
        _one(config, project, path, english, outcome)
    return outcome


def _one(config, project, path: str, english: set[str], outcome: Outcome) -> None:
    """One reviewed file, with the lock and failure notes every piece of
    work in a project gets (jobs.run)."""
    name = translated_name(path)
    done = jobs.run(
        config,
        project,
        FOLDER,
        name,
        f"Working_On/{path}",
        lambda work: _translate(config, project, path, name, work, english, outcome),
    )
    if done.status == jobs.ATTENTION:
        outcome.attention.append((path, done.why))
    elif done.status == jobs.FAILED:
        outcome.failed.append((path, done.why))


def _translate(config, project, path, name, work: Path, english, outcome) -> str | None:
    """Download, translate, upload. Returns why it failed, or None."""
    try:
        local = nextcloud.download(project.path("working_on", path), work / "in")
    except nextcloud.NextcloudError as exc:
        return f"download failed: {state.short_error(str(exc))}"
    # The name translate.py expects (..._CORRECTED.docx, whatever the
    # reviewer's spelling): the output then gets the report's name.
    source = local.with_name(_source_name(path))
    local.rename(source)
    if unchanged(project, path, source, work):
        logger.warning(
            "%s: Working_On/%s has the machine transcript's words exactly: "
            "translated as asked; the report asks for a check",
            project.name,
            path,
        )
        outcome.unchanged.append(path)
    if state.sha1_of(source) in english:
        outcome.english.append(path)
        return None
    try:
        backend = _backend(config)
        written, result = translate.translate_file(source, work / "out", backend)
    except translate.QuotaReached as exc:
        _RUN.stopped = f"translation stopped for this run: {exc}"
        logger.warning("%s", _RUN.stopped)
        return None  # not this file's fault: no failure note
    except translate.TranslationError as exc:
        if _unreachable(exc):
            # The connection went in the middle: not this file's fault.
            _RUN.stopped = f"translation stopped for this run: {exc}"
            logger.warning("%s", _RUN.stopped)
            return None
        logger.warning("%s: Working_On/%s not translated: %s", project.name, path, exc)
        return state.short_error(str(exc))
    if written is None:
        translate.record(result, "english", None, project.name)
        outcome.english.append(path)
        logger.info(
            "%s: Working_On/%s is in English: nothing to translate", project.name, path
        )
        return None
    target = project.path("translated", name)
    try:
        # Never over a translation that appeared meanwhile (another machine,
        # a person): --ignore-existing.
        nextcloud.upload_file(written, target, overwrite=False)
    except nextcloud.NextcloudError as exc:
        translate.record(result, "upload failed", written, project.name)
        return f"translated, but the upload failed: {state.short_error(str(exc))}"
    translate.record(result, "translated", written, project.name)
    flagged = sum(result.flagged.values())
    outcome.translated.append((path, flagged))
    logger.info(
        "%s: translated Working_On/%s -> Translated/%s (%d lines, %d flagged)",
        project.name,
        path,
        name,
        len(result.source.to_translate),
        flagged,
    )
    return None

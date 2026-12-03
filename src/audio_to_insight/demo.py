"""The whole pipeline on public audio (make demo; owner, 2026-10-31).

    python -m audio_to_insight.demo [--backend dkfz|blablador|ollama]
                                    [--model M] [--coding-model M]

A demonstration project with the two public-domain readings of the speech
test (speech-test/: English and German, LibriVox, credited in its
NOTICE.txt, checked against PACK.json) goes through every stage of a real
run, with the real code and the real models of this machine:

  1. a run: language check, transcription, word timing, speakers, the
     reviewer DOCX into Working_On, the machine copy into AI_Backup;
  2. the review, done by the demo in the reviewer's place: each DOCX is
     copied as ..._CORRECTED.docx (in a real project a person corrects and
     de-identifies it first; here the text is public and needs neither);
  3. a second run: translation of the German reading into English (the
     English one needs none), then the AI coding pass of both into a .qdpx.

No interview data, nothing in Nextcloud, nothing sent except to the
backend named for translation and coding (with --backend ollama nothing
leaves the Mac at all: the fully local path). Its project, records and
timing rows are kept apart, in ~/audio-to-insight/system/demo/, so they
never mix with the thesis data; it is replaced each time. At the end it
says, stage by stage, what worked and where to look.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from audio_to_insight import layout, nextcloud, pipeline, services, warmup
from audio_to_insight.config import REPO, REPO_CONFIG, Config, home_dir

logger = logging.getLogger(__name__)

PROJECT = "audio-to-insight demo"
REMOTE = "demo"
# Participant folders: one public-domain reading each.
READINGS = {"ID1": "en", "ID2": "de"}
CONTEXT = "a demonstration with two public-domain readings"


def folder() -> Path:
    return home_dir() / "demo"


def _settings(backend: str, model: str | None, coding_model: str | None) -> dict:
    """This machine's config.yaml (its engines and settings), pointed at the
    demo project, with the chosen backend for translation and coding."""
    source = Path(os.environ.get("AUDIO_TO_INSIGHT_CONFIG") or REPO_CONFIG)
    if not source.exists():
        source = REPO / "config" / "config.example.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    raw["nextcloud"] = {"remote": REMOTE}
    translation = {"enabled": True, "backend": backend}
    if model:
        translation["model"] = model
    raw["translation"] = translation
    coding = {"enabled": True, "backend": backend, "reviewer": "Demo reviewer"}
    # A demonstration needs some model; the run's own is chosen with make
    # coding-eval. Unless named: the service's coding model, else its
    # translation model (services.yaml).
    coding["model"] = (
        coding_model
        or model
        or services.coding_model(backend)
        or services.translation_model(backend)
    )
    raw["coding"] = coding
    raw["benchmark"] = {"enabled": True, "output": "bench.jsonl"}  # demo's own
    return raw


def prepare(backend: str, model: str | None, coding_model: str | None) -> Config:
    """A fresh demo folder: the project with its two readings, rclone
    pointed at it, the demo's own state. Returns the demo's config."""
    base = folder()
    if base.exists():
        shutil.rmtree(base)  # public test data only, made by the last demo
    projects = base / "projects"
    project = projects / PROJECT
    for participant, code in READINGS.items():
        target = project / layout.FOLDERS["recordings"] / participant
        target.mkdir(parents=True)
        # The team's step in a real project: audio copied into Recordings.
        shutil.copyfile(warmup.recording(code), target / f"{code}.flac")
    (project / layout.MARKER_NAME).write_text(
        layout.MARKER_TEXT + f'\ncoding_context: "{CONTEXT}"\n', encoding="utf-8"
    )
    work = base / "work"
    (work / "state").mkdir(parents=True)
    conf = base / "rclone.conf"
    conf.write_text(
        f"[{REMOTE}]\ntype = alias\nremote = {projects}\n", encoding="utf-8"
    )
    config_file = base / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(_settings(backend, model, coding_model), sort_keys=False),
        encoding="utf-8",
    )
    os.environ["AUDIO_TO_INSIGHT_WORK"] = str(work)
    nextcloud.COMMON_FLAGS[:] = ["--config", str(conf)]
    return Config.load(config_file)


def review(project: Path) -> list[Path]:
    """The reviewer's step, done by the demo: every Working_On DOCX copied
    as ..._CORRECTED.docx beside it (public text: nothing to correct or
    de-identify)."""
    made = []
    working = project / layout.FOLDERS["working_on"]
    for docx in sorted(working.rglob("*_transcript.docx")):
        corrected = docx.with_name(docx.stem + "_CORRECTED.docx")
        shutil.copyfile(docx, corrected)
        made.append(corrected)
    return made


def check(project: Path) -> list[tuple[str, bool, str]]:
    """(stage, passed, what was found) for the summary."""
    backup = project / layout.FOLDERS["ai_backup"]
    working = project / layout.FOLDERS["working_on"]
    translated = project / layout.FOLDERS["translated"]
    coding = project / layout.FOLDERS["ai_coding"]
    markers = list(backup.rglob(".complete.*.json"))
    docx = list(backup.rglob("*_transcript*.docx"))
    corrected = list(working.rglob("*_CORRECTED.docx"))
    translations = list(translated.glob("*_TRANSLATED.docx"))
    results = list((coding / ".results").glob("*.json"))
    qdpx = list(coding.glob("*.qdpx"))
    report = project / layout.FOLDERS["processing"] / "RUN_REPORT.txt"
    return [
        ("transcribed (completion markers)", len(markers) == 2, f"{len(markers)} of 2"),
        (
            "reviewer DOCX in Working_On, machine DOCX in AI_Backup",
            len(docx) >= 2,
            f"{len(docx)}",
        ),
        (
            "review simulated (_CORRECTED)",
            len(corrected) == 2,
            f"{len(corrected)} of 2",
        ),
        (
            "German translated into English",
            len(translations) == 1,
            f"{len(translations)} of 1",
        ),
        (
            "AI-coded (one coding per transcript)",
            len(results) == 2,
            f"{len(results)} of 2",
        ),
        (
            "AI coding project (.qdpx)",
            len(qdpx) >= 1,
            ", ".join(p.name for p in qdpx) or "none",
        ),
        (
            "run report",
            report.exists(),
            str(report.relative_to(project)) if report.exists() else "none",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="audio_to_insight.demo", description=__doc__.split("\n\n")[0]
    )
    p.add_argument(
        "--backend",
        default=None,
        choices=services.names(),
        help="default: this machine's choice at make setup, else dkfz",
    )
    p.add_argument(
        "--model",
        help="the translation model (default: the service's, config/services.yaml)",
    )
    p.add_argument(
        "--coding-model",
        help="the coding model (default: --model, else the service's)",
    )
    args = p.parse_args(argv)
    args.backend = args.backend or services.default_backend()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s"
    )

    # Never beside a real run on this machine: the real run lock is held
    # for the whole demo.
    real = pipeline._hold_run_lock(SimpleNamespace(state_dir=home_dir() / "state"))
    if real is None:
        print(
            "A run is going on this computer; try the demo when it has finished.",
            file=sys.stderr,
        )
        return 1
    try:
        config = prepare(args.backend, args.model, args.coding_model)
    except Exception as exc:  # noqa: BLE001 - say what is wrong, no traceback
        print(f"The demo could not be prepared: {exc}", file=sys.stderr)
        return 2
    project = folder() / "projects" / PROJECT
    # Its own log, as a run's (in the demo's folder): what went wrong can be
    # read after the window is closed.
    log = pipeline._setup_file_logging(config)
    local = args.backend == "ollama"
    print(
        f"Demo in {folder()}: two public-domain readings, translation and coding "
        f"through {args.backend}" + (" (nothing leaves this Mac)" if local else "")
    )
    try:
        print("\n== 1. The run: transcription, word timing, speakers, DOCX")
        pipeline.run_once(config)
        made = review(project)
        print(
            f"\n== 2. The review, done by the demo: {len(made)} file(s) marked _CORRECTED"
        )
        unfinished = not_reviewed(project)
        if unfinished:
            print(
                f"   The first run did not finish {', '.join(unfinished)}: no "
                "transcript to review. Why: the lines above, and the log "
                f"({config.log_path}). The next run tries it again, but too "
                "late for the review."
            )
        print("\n== 3. The next run: translation, then the AI coding pass")
        pipeline.run_once(config)
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C).", file=sys.stderr)
        return 130
    finally:
        real.close()
        logging.getLogger().removeHandler(log)
        log.close()
    results = check(project)
    print("\nWhat the demo found:")
    for stage, passed, found in results:
        print(f"  {'ok  ' if passed else 'MISS'}  {stage}: {found}")
    print(f"\nLook at it: {project}")
    print("  The run report (Processing/RUN_REPORT.txt) says why a stage is missing.")
    print(
        f"  Its records and timing rows: {folder() / 'work' / 'state'} (apart from the thesis data)"
    )
    print(f"  Its log: {config.log_path}")
    if not all(passed for _, passed, _ in results):
        print("\nNot every stage ran. " + why_missing(unfinished), file=sys.stderr)
        return 3
    return 0


def not_reviewed(project: Path) -> list[str]:
    """The readings with no reviewer DOCX in Working_On after the first run
    (the demo's review needs one), as Recordings/<ID>/<file>."""
    working = project / layout.FOLDERS["working_on"]
    return [
        f"Recordings/{participant}/{code}.flac"
        for participant, code in READINGS.items()
        if not (working / participant / code / f"{code}_transcript.docx").is_file()
    ]


def why_missing(unfinished: list[str]) -> str:
    """The likely reason, for the closing line: a reading the first run did
    not finish has no review, so no translation or coding either, whatever
    the backend; else translation or coding did not reach their backend."""
    if unfinished:
        return (
            f"The first run did not finish {', '.join(unfinished)}, so the demo "
            "could not review it, and it was neither translated nor coded. The "
            "first run's lines and the log say why."
        )
    return (
        "Translation and coding need their backend: a key in .env "
        "(DKFZ_API_KEY, BLABLADOR_API_KEY), Ollama running with the model, and "
        "a coding model (CODING_MODEL=...). The run report says which."
    )


if __name__ == "__main__":
    sys.exit(main())

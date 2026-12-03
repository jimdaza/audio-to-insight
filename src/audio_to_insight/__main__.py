"""Entry point.

python -m audio_to_insight --once      process what is waiting, then exit
                                       (make schedule runs it every hour)
python -m audio_to_insight --dry-run   plan only; write nothing, send nothing
python -m audio_to_insight --once --engine omni   force one engine (a test run)
python -m audio_to_insight --once --translate-only   only the translations waiting
python -m audio_to_insight --once --code-only        only the AI coding waiting
python -m audio_to_insight --wer       word error rate of machine vs corrected
python -m audio_to_insight --new-project NAME   create a project in Nextcloud
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys

# No usage reports, ever (CLAUDE.md, hard rule 7; docs/EGRESS-AUDIT.md): set
# before any library is imported, the same list as scripts/privacy_env.sh.
PRIVACY_ENV = {
    "PYANNOTE_METRICS_ENABLED": "false",
    "OTEL_SDK_DISABLED": "true",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "WANDB_MODE": "disabled",
    "DISABLE_SAFETENSORS_CONVERSION": "true",
}
os.environ.update(PRIVACY_ENV)
os.environ.pop("PYANNOTEAI_API_KEY", None)


def _stop_like_ctrl_c(signum, frame):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    # A stop request (systemctl stop, docker stop, a shutdown, launchd) takes
    # the same way out as Ctrl+C: the engine is stopped, the lock note in
    # Nextcloud removed, the saved transcription kept for the next run.
    signal.signal(signal.SIGTERM, _stop_like_ctrl_c)
    parser = argparse.ArgumentParser(prog="audio_to_insight")
    # Every run processes what is waiting and exits; --once says so
    # explicitly (scripts/native.sh passes it). Runs on a schedule come from
    # launchd (make schedule), never a resident loop.
    parser.add_argument("--once", action="store_true", help="process and exit")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="plan only: no writes, no uploads, no egress",
    )
    parser.add_argument(
        "--forget-project",
        metavar="NAME",
        help="remove what this machine keeps about a finished project "
        "(after unsharing it); shows what would go unless --confirm",
    )
    parser.add_argument(
        "--drop-bench",
        action="store_true",
        help="with --forget-project: also remove its benchmark rows (thesis data)",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="with --forget-project: actually remove",
    )
    parser.add_argument(
        "--wer",
        action="store_true",
        help="compare machine transcripts with the reviewers' _CORRECTED "
        "versions (read only); writes wer.csv in the state folder",
    )
    parser.add_argument(
        "--new-project",
        metavar="NAME",
        help="create a ready-to-use project folder in Nextcloud (layout, "
        "READMEs, marker); never touches an existing folder",
    )
    parser.add_argument(
        "--translate-only",
        action="store_true",
        help="translate the reviewed transcripts waiting, transcribe nothing",
    )
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="AI-code the translated transcripts waiting, nothing else",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "whisper", "omni"),
        default=None,
        help="force one engine for every recording of this run (a test run): "
        "whisper or omni; auto (the default) is the route table. Each engine's "
        "output gets its own suffix in AI_Backup, so neither overwrites the other",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.engine:
        import os

        # Read by Config.load (config.force_engine): this run only.
        os.environ["AUDIO_TO_INSIGHT_ENGINE"] = args.engine

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    log = logging.getLogger("audio_to_insight")

    from audio_to_insight import pipeline

    if args.wer or args.new_project:
        from audio_to_insight import newproject, wer
        from audio_to_insight.config import Config, ConfigError

        try:
            config = Config.load()
        except ConfigError as exc:
            log.error("%s", exc)
            return 2
        from audio_to_insight.nextcloud import NextcloudError, ReadOnlyViolation

        try:
            if args.new_project:
                return newproject.create(config, args.new_project)
            return wer.run(config)
        except ReadOnlyViolation:
            raise
        except NextcloudError as exc:  # offline, VPN: one line, no traceback
            log.error("%s", exc)
            return 3
        except KeyboardInterrupt:
            log.warning("Stopped (Ctrl+C or a stop request).")
            return 130

    if args.forget_project:
        return pipeline.forget(
            args.forget_project, drop_bench=args.drop_bench, confirm=args.confirm
        )

    return pipeline.run(
        dry_run=args.dry_run,
        translate_only=args.translate_only,
        code_only=args.code_only,
    )


if __name__ == "__main__":
    sys.exit(main())

"""Mac notifications when work finishes (owner's request, 2026-10-30):
transcriptions and translations of a run, a translation by hand, the
coding evaluation, a model comparison.

macOS's own notifications (Notification Center), sent with `osascript`,
nothing installed. Only counts and project names, never a file name or a
word of an interview: a notification shows on the screen and stays in
Notification Center. A run that did nothing sends nothing, so an hourly
schedule is quiet until there is news. Never fails anything: a notification
that cannot be shown is skipped.

Off with AUDIO_TO_INSIGHT_NOTIFY=0 (in .env). Only on a Mac: the Linux VM
has no screen (Nextcloud's own activity notifications tell the team there).

    python -m audio_to_insight.notify "Title" "Message"   (for the scripts)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

TITLE = "audio-to-insight"

# The text arrives as arguments, never inside the script: nothing in a
# project name can change what osascript runs.
_SCRIPT = [
    "-e",
    "on run argv",
    "-e",
    (
        "display notification (item 2 of argv) with title (item 1 of argv) "
        'subtitle (item 3 of argv) sound name "Glass"'
    ),
    "-e",
    "end run",
]


def enabled() -> bool:
    return (
        sys.platform == "darwin"
        and os.environ.get("AUDIO_TO_INSIGHT_NOTIFY", "1").strip() != "0"
        and shutil.which("osascript") is not None
    )


def send(message: str, subtitle: str = "", title: str = TITLE) -> bool:
    """Show one notification. True when it was handed to macOS."""
    if not enabled() or not message:
        return False
    try:
        subprocess.run(
            ["osascript", *_SCRIPT, title, message[:240], subtitle[:120]],
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def _count(n: int, what: str) -> str:
    return f"{n} {what}"


def run_message(summary: dict[str, dict[str, int]]) -> tuple[str, str] | None:
    """(message, subtitle) for a finished run, or None when nothing
    happened. `summary`: project -> transcribed, translated, coded,
    attention."""
    parts, names = [], []
    attention = 0
    for project, counts in sorted(summary.items()):
        done = [
            _count(counts[key], label)
            for key, label in (
                ("transcribed", "transcribed"),
                ("translated", "translated"),
                ("coded", "AI-coded"),
            )
            if counts.get(key)
        ]
        attention += counts.get("attention", 0)
        if done:
            parts.append(f"{project}: {', '.join(done)}")
            names.append(project)
    if not parts and not attention:
        return None
    message = "; ".join(parts) or "Nothing new finished"
    if attention:
        message += (
            f". {attention} need{'s' if attention == 1 else ''} attention: "
            "see RUN_REPORT.txt in Processing"
        )
    subtitle = "Run finished" if len(names) != 1 else f"Run finished: {names[0]}"
    return message, subtitle


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(
            'usage: python -m audio_to_insight.notify "Title" "Message"',
            file=sys.stderr,
        )
        return 2
    title, message = (args + [""])[:2] if len(args) > 1 else (TITLE, args[0])
    send(message, title=title)
    return 0


if __name__ == "__main__":
    sys.exit(main())

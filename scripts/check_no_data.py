#!/usr/bin/env python3
"""Pre-commit hook: refuse to commit participant data.

.gitignore is the first line of defence, but a `git add -f` or a mis-scoped
pattern can still stage an interview. This hook is the second line: it fails on
file type and on path, regardless of what .gitignore says.
"""

from __future__ import annotations

import sys

BANNED_SUFFIXES = {
    # audio and video
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".opus",
    ".aac",
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    # transcript and derived formats
    ".docx",
    ".doc",
    ".odt",
    ".srt",
    ".vtt",
    ".tsv",
    ".rtf",
    ".qdpx",
    ".qde",
    # credential containers
    ".env",
    ".pem",
    ".p12",
    ".pfx",
    ".keychain",
}

BANNED_PATH_PARTS = {
    "data",
    "work",
    "staging",
    "transcripts",
    "coded",
    "recordings",
    "ai_backup",
    "working_on",
    "egress",
    "models",
}

ALLOWED_PREFIXES = ("tests/fixtures/", "docs/examples/")
ALLOWED_EXACT = {
    # The install's speech test (audio_to_insight.warmup): two public-domain
    # LibriVox readings, by name only, so no other audio slips in beside them.
    "speech-test/en.flac",
    "speech-test/de.flac",
    ".env.example",
    "config/config.example.yaml",
    "config/rclone.conf.example",
}


def is_allowed(path: str) -> bool:
    normalized = path.replace("\\", "/")
    if normalized in ALLOWED_EXACT:
        return True
    if normalized.endswith(".example") or ".example." in normalized:
        return True
    return normalized.startswith(ALLOWED_PREFIXES)


def check(path: str) -> str | None:
    if is_allowed(path):
        return None

    normalized = path.replace("\\", "/").lower()

    for suffix in BANNED_SUFFIXES:
        if normalized.endswith(suffix):
            return f"{path}: participant-data or credential file type ({suffix})"

    parts = normalized.split("/")[:-1]
    for part in parts:
        if part in BANNED_PATH_PARTS:
            return f"{path}: lives under a data directory ({part}/)"

    return None


def main(argv: list[str]) -> int:
    problems = [msg for msg in (check(p) for p in argv[1:]) if msg]
    if problems:
        print(
            "Refusing to commit. Participant data must never enter git.\n",
            file=sys.stderr,
        )
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        print(
            "\nIf this is genuinely a fixture or an example, put it under\n"
            "tests/fixtures/ or docs/examples/, or give it an .example suffix.\n"
            "See CLAUDE.md, Hard rules, item 5.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

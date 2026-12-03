#!/usr/bin/env python3
"""Pre-commit hook: enforce the project's ASCII-only punctuation convention.

Rejects Unicode lookalikes that creep in from word processors and chat clients:
em dashes, curly quotes, non-breaking spaces, ellipsis characters, arrows.

Non-ASCII letters are allowed, because author names and place names legitimately
contain them (Juelich, Medellin, Asuncion, Guarani). Only punctuation and
whitespace lookalikes are blocked.
"""

from __future__ import annotations

import sys
import unicodedata

# codepoint -> suggested ASCII replacement
BANNED = {
    "—": "-",  # em dash
    "–": "-",  # en dash
    "‒": "-",  # figure dash
    "―": "-",  # horizontal bar
    "‘": "'",  # left single quote
    "’": "'",  # right single quote
    "‚": "'",  # single low quote
    "“": '"',  # left double quote
    "”": '"',  # right double quote
    "„": '"',  # double low quote
    "…": "...",  # ellipsis
    " ": " ",  # non-breaking space
    " ": " ",  # figure space
    " ": " ",  # narrow no-break space
    " ": " ",  # thin space
    "\u200b": "",  # zero-width space
    "﻿": "",  # BOM / zero-width no-break space
    "→": "->",
    "←": "<-",
    "⇒": "=>",
    "•": "-",  # bullet
    "·": "-",  # middle dot
    "−": "-",  # minus sign
    "«": '"',
    "»": '"',
    "′": "'",  # prime
    "″": '"',  # double prime
}

SKIP_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".ico", ".woff", ".woff2")

# This file necessarily contains every character it bans, in the table above.
SELF = "check_ascii.py"


def check(path: str) -> list[str]:
    # The speaker model pack is third-party files, kept unmodified.
    if path.replace("\\", "/").startswith("model-pack/"):
        return []
    if path.endswith(SKIP_SUFFIXES) or path.endswith(SELF):
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
        return []

    problems: list[str] = []
    for lineno, line in enumerate(lines, 1):
        for col, char in enumerate(line, 1):
            if char in BANNED:
                name = unicodedata.name(char, f"U+{ord(char):04X}")
                problems.append(
                    f"{path}:{lineno}:{col}: {name} "
                    f"(U+{ord(char):04X}) - use {BANNED[char]!r}"
                )
    return problems


def main(argv: list[str]) -> int:
    problems: list[str] = []
    for path in argv[1:]:
        problems.extend(check(path))

    if problems:
        print("ASCII-only convention violated:\n", file=sys.stderr)
        for problem in problems[:50]:
            print("  " + problem, file=sys.stderr)
        if len(problems) > 50:
            print(f"  ... and {len(problems) - 50} more", file=sys.stderr)
        print(
            "\nSee CLAUDE.md, Conventions. Fix these or run:\n"
            "  python3 scripts/check_ascii.py --fix <files>",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fix":
        for target in sys.argv[2:]:
            try:
                with open(target, encoding="utf-8") as fh:
                    text = fh.read()
            except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
                continue
            for bad, good in BANNED.items():
                text = text.replace(bad, good)
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(text)
            print(f"fixed: {target}")
        sys.exit(0)
    sys.exit(main(sys.argv))

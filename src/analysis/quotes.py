"""Find a model's quote in the real text, or reject it.

A language model asked for "verbatim" quotes still sometimes paraphrases,
merges sentences or invents. Every quote is located in the source text; only
quotes that are found become coded passages. Rejected quotes are counted and
reported: that rate is itself a finding about the model.

Matching is exact first, then tolerant of whitespace, letter case and
typographic quote marks, which models routinely change. Nothing fuzzier: a
"close enough" match could code a passage the model never pointed at.

For quotes in the original language (2026-10-30, the coding evaluation):
also tolerant of what Arabic and Persian writing leaves optional or spells
two ways, which models change as they change case in English: the vowel
marks (harakat) and the tatweel are ignored; the alef forms, the Arabic and
Persian yeh, and the Arabic and Persian kaf count as one letter each; and
direction marks and the zero-width non-joiner are ignored. Every other
letter must match.
"""

from __future__ import annotations

import re

_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)

MIN_QUOTE_CHARS = 12  # shorter "quotes" match by accident

# Ignored when comparing: Arabic vowel marks and the superscript alef, the
# tatweel, direction marks, the zero-width non-joiner and joiner.
_IGNORED = set(
    [chr(c) for c in range(0x064B, 0x0653)]
    + ["\u0670", "\u0640", "\u200c", "\u200d", "\u200e", "\u200f", "\u061c"]
)
# One letter each: alef with hamza or madda -> alef; Arabic yeh and alef
# maksura -> Persian yeh; Arabic kaf -> Persian kaf.
_SAME_LETTER = {
    "\u0623": "\u0627",
    "\u0625": "\u0627",
    "\u0622": "\u0627",
    "\u0671": "\u0627",
    "\u064a": "\u06cc",
    "\u0649": "\u06cc",
    "\u0643": "\u06a9",
}


def _canonical(text: str) -> tuple[str, list[int]]:
    """Lower-cased, whitespace-collapsed text, plus a map from each canonical
    character back to its index in the original."""
    out: list[str] = []
    index: list[int] = []
    previous_space = True
    for i, ch in enumerate(text.translate(_TRANSLATE)):
        if ch in _IGNORED:
            continue
        ch = _SAME_LETTER.get(ch, ch)
        if ch.isspace():
            if previous_space:
                continue
            out.append(" ")
            index.append(i)
            previous_space = True
        else:
            # Some letters lower-case to two characters ("I" with a dot
            # becomes "i" plus a combining dot): each maps back to the same
            # original index, or every later passage would shift.
            for low in ch.lower():
                out.append(low)
                index.append(i)
            previous_space = False
    return "".join(out), index


def locate(quote: str, text: str) -> tuple[int, int] | None:
    """(start, end) of the quote in `text`, or None if it is not really there.

    If the quote occurs more than once, the first occurrence is used.
    """
    quote = quote.strip().strip('"').strip()
    if len(quote) < MIN_QUOTE_CHARS:
        return None
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote)
    canon_text, index = _canonical(text)
    canon_quote, _ = _canonical(quote)
    canon_quote = canon_quote.strip()
    if len(canon_quote) < MIN_QUOTE_CHARS:
        return None
    found = canon_text.find(canon_quote)
    if found < 0:
        return None
    start = index[found]
    end = index[found + len(canon_quote) - 1] + 1
    return start, end


def split_chunks(text: str, max_chars: int) -> list[tuple[int, str]]:
    """Split on paragraph boundaries into chunks of at most ~max_chars.

    Returns (offset, chunk) pairs; a single paragraph longer than max_chars is
    split on sentence ends. Quotes are always located in the full text, so
    chunk boundaries never shift offsets.
    """
    chunks: list[tuple[int, str]] = []
    current_start, current = 0, ""
    for match in re.finditer(r"[^\n]*\n|[^\n]+$", text):
        para = match.group(0)
        if current and len(current) + len(para) > max_chars:
            chunks.append((current_start, current))
            current_start, current = match.start(), ""
        if not current:
            current_start = match.start()
        current += para
        while len(current) > max_chars:
            cut = current.rfind(". ", 0, max_chars)
            cut = cut + 2 if cut > max_chars // 2 else max_chars
            chunks.append((current_start, current[:cut]))
            current_start += cut
            current = current[cut:]
    if current.strip():
        chunks.append((current_start, current))
    return chunks

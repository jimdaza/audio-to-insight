"""Score transcripts against a reviewer's corrected version, with
language-aware normalization. For choosing a speech engine (owner's test,
2026-10-09: Georgian and Arabic), not part of a pipeline run.

    python -m audio_to_insight.score --ref CORRECTED.docx --lang ka \\
        --hyp AI_Backup.docx --hyp trial.fastconformer.txt --to 13:57

Read only, entirely local: files are read from disk, nothing is sent
anywhere. A .docx (the pipeline's layout) or a .txt with the same lines,
"[HH:MM:SS - HH:MM:SS] text", is accepted on either side. With --from/--to
only lines starting in that range count, on both sides, so a reference that
covers part of a recording is scored fairly. Output: numbers only, printed
and appended to a CSV; no transcript text.

Normalization, the same on both sides:
  - always: Unicode NFC, timestamps removed, [bracketed notes] removed
    (reviewers mark interpreter notes that way), lower case;
  - ka: Mtavruli capitals mapped to Mkhedruli, Georgian letters only;
  - ar: diacritics and tatweel removed, alef forms, alef maqsura and
    ta marbuta unified, Arabic letters only;
  - otherwise: letters and digits of any script.

Measures: CER first (primary for Georgian and Arabic, where words are long
and spelling varies), WER with substitutions, deletions and insertions,
the deletion rate (text missing, e.g. truncated segments), repeated 5-grams
in the hypothesis (a model looping), and script fidelity (share of the
hypothesis's letters in the expected script).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# A line that starts with a time, as the pipeline's DOCX writes it
# ("[00:01:02 - 00:01:05] text") and the ways people and tools vary it:
# with or without brackets or parentheses, "-", "->", "-->" or an arrow
# character (Word turns "->" into one) between the
# times, milliseconds, only a start time, or a speaker label (up to 50
# characters, e.g. "SPEAKER_00" or a name in a table row) before it.
# After a label, a time counts only in brackets or as a range, so a header
# line such as "Duration: 00:21:26" is never taken for a transcript line.
_TIME = r"(\d{1,2}):(\d{2}):(\d{2})(?:[.,]\d{1,3})?"
LINE = re.compile(
    r"^\s*(?P<label>[^\[\]()]{0,50}?[\s:|])??(?P<open>[\[(])?\s*"
    + r"(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})(?:[.,]\d{1,3})?"
    + r"(?P<range>\s*(?:-+>?|\u2192|\u27f6|\u21d2|\u2013|\u2014|to)\s*"
    + r"\d{1,2}:\d{2}:\d{2}(?:[.,]\d{1,3})?)?"
    + r"\s*[\])]?\s*[:\-]?\s*(?P<text>.*)$"
)
_SRT_TIME = re.compile(r"^\s*" + _TIME + r"\s*-->\s*")
# Invisible direction marks: the pipeline puts them around timestamps in
# right-to-left transcripts, and Word adds marks of its own when reviewers edit
# Arabic or Persian. Removed before a line is read.
BIDI_MARKS = re.compile("[\u200e\u200f\u061c\u202a-\u202e\u2066-\u2069]")
# The pipeline's speaker labels, on their own line.
# Any case: reviewers retype labels ("speaker_01", "Speaker_00"; 2026-10-28).
SPEAKER_LABEL = re.compile(r"^\s*SPEAKER_\d+\s*:?\s*$", re.IGNORECASE)
BRACKETED = re.compile(r"\[[^\]]*\]")

# Georgian: Mkhedruli letters U+10D0-U+10FF; Mtavruli capitals U+1C90-U+1CBF
# map onto them one to one (U+1C90 + n -> U+10D0 + n).
_KA_LETTERS = re.compile(r"[^ა-ჿ ]+")
# Arabic letters (hamza to yeh); diacritics U+064B-U+0652, U+0670 and
# tatweel U+0640 are removed first.
_AR_DIACRITICS = re.compile(r"[ً-ْٰـ]")
_AR_LETTERS = re.compile(r"[^ء-ي ]+")
_AR_UNIFY = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})

SCRIPTS = {
    "ka": lambda ch: "Ⴀ" <= ch <= "ჿ" or "Ა" <= ch <= "Ჿ",
    "ar": lambda ch: "؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ",
}

COLUMNS = [
    "computed_at",
    "language",
    "reference",
    "hypothesis",
    "from",
    "to",
    "ref_chars",
    "ref_words",
    "hyp_words",
    "cer",
    "wer",
    "substitutions",
    "deletions",
    "insertions",
    "deletion_rate",
    "repeated_5grams",
    "script_share",
]


def parse_time(value: str | None) -> float | None:
    """'13:57', '0:13:57' or '837' (seconds) -> seconds."""
    if value in (None, ""):
        return None
    parts = [float(p) for p in str(value).split(":")]
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


class NotADocx(ValueError):
    """A file that python-docx cannot open (an old .doc, or damaged)."""


def docx_lines(path: Path) -> list[tuple[str, bool]]:
    """(text, all bold) per line of a .docx, in document order: the one DOCX
    reader of the pipeline (WER, translation, coding). A line break inside a
    paragraph (Shift+Enter) starts a new line; a table row is one line (time
    | speaker | text, as some reviewers lay it out; a merged cell counts
    once)."""
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(str(path))
    except (PackageNotFoundError, ValueError, KeyError) as exc:
        raise NotADocx(
            f"{Path(path).name} cannot be opened as a Word .docx file (an old "
            ".doc, or damaged?): open it in Word and save it as .docx"
        ) from exc
    found: list[tuple[str, bool]] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            runs = [r for r in para.runs if r.text.strip()]
            bold = bool(runs) and all(r.bold for r in runs)
            for line in para.text.splitlines() or [""]:
                found.append((line, bold))
        elif tag == "tbl":
            for row in Table(child, doc).rows:
                seen, cells = set(), []
                for cell in row.cells:
                    if id(cell._tc) not in seen:
                        seen.add(id(cell._tc))
                        cells.append(" ".join(p.text for p in cell.paragraphs))
                found.append((" ".join(c for c in cells if c.strip()), False))
    return found


def _srt(raw: list[str]) -> list[tuple[float | None, str]]:
    """Subtitle files (.srt, as whisperx writes them): time line, then text."""
    out, current, text = [], None, []
    for line in raw + [""]:
        m = _SRT_TIME.match(line)
        if m:
            h, mi, s = (int(x) for x in m.group(1, 2, 3))
            current, text = h * 3600 + mi * 60 + s, []
        elif not line.strip():
            if current is not None and text:
                out.append((current, " ".join(text)))
            current, text = None, []
        elif current is not None:
            text.append(line.strip())
    return out


def read_lines(path: Path) -> list[tuple[float | None, str]]:
    """(start seconds or None, text) per transcript line of a .docx, .srt or
    .txt. A file without any timestamps gives (None, line) for every line."""
    suffix = path.suffix.lower()
    if suffix == ".docx":
        raw = [text for text, _ in docx_lines(path)]
    else:
        raw = path.read_text(encoding="utf-8-sig").splitlines()
    raw = [BIDI_MARKS.sub("", line) for line in raw]
    if suffix == ".srt":
        return _srt(raw)
    timed: list[tuple[float | None, str]] = []
    for line in raw:
        m = LINE.match(line)
        if m and m["label"] and not (m["open"] or m["range"]):
            m = None  # "Duration: 00:21:26" and the like: a header line
        if m:
            seconds = int(m["h"]) * 3600 + int(m["m"]) * 60 + int(m["s"])
            timed.append((seconds, m["text"].strip()))
        elif SPEAKER_LABEL.match(line):
            continue  # a speaker label is not something anyone said
        elif timed and line.strip():
            # Text on the lines after a time (a time on its own line, or a
            # passage over several paragraphs) belongs to that time.
            t, text = timed[-1]
            timed[-1] = (t, f"{text} {line.strip()}".strip())
    if timed:
        return timed
    return [(None, line) for line in raw if line.strip()]


def layout_of(line: str) -> str:
    """The shape of a line without its content: digits become 9, letters a.
    Safe to show or share: no word survives."""
    return "".join("9" if ch.isdigit() else "a" if ch.isalpha() else ch for ch in line)[
        :80
    ]


def has_times(lines: list[tuple[float | None, str]]) -> bool:
    return bool(lines) and all(t is not None for t, _ in lines)


def select(
    lines: list[tuple[float | None, str]], start: float | None, end: float | None
) -> str:
    if start is None and end is None:
        return "\n".join(t for _, t in lines)
    if not has_times(lines):
        raise ValueError(
            "no timestamps found, so a time range cannot be applied (for "
            "Whisper use the AI_Backup .docx or .srt, not the .txt)"
        )
    lo = start or 0.0
    hi = end if end is not None else float("inf")
    return "\n".join(text for t, text in lines if lo <= t < hi)


def normalize(text: str, language: str | None) -> str:
    text = unicodedata.normalize("NFC", BRACKETED.sub(" ", text))
    if language == "ka":
        text = "".join(
            chr(ord(ch) - 0x1C90 + 0x10D0) if "Ა" <= ch <= "Ჿ" else ch for ch in text
        )
        text = _KA_LETTERS.sub(" ", text)
    elif language == "ar":
        text = _AR_DIACRITICS.sub("", text).translate(_AR_UNIFY)
        text = _AR_LETTERS.sub(" ", text)
    else:
        text = "".join(ch if ch.isalnum() else " " for ch in text.casefold())
    return " ".join(text.split())


def repeated_ngrams(words: list[str], n: int = 5) -> int:
    """How many n-grams occur more than once, counting the repeats only."""
    grams = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return sum(c - 1 for c in grams.values() if c > 1)


def script_share(text: str, language: str | None) -> float | None:
    """Share of the letters in `text` that belong to the language's script."""
    test = SCRIPTS.get(language or "")
    letters = [ch for ch in BRACKETED.sub(" ", text) if ch.isalpha()]
    if test is None or not letters:
        return None
    return round(sum(1 for ch in letters if test(ch)) / len(letters), 4)


def score(reference: str, hypothesis: str, language: str | None) -> dict:
    """Both raw (selected) texts in, measures out."""
    import jiwer

    ref, hyp = normalize(reference, language), normalize(hypothesis, language)
    if not ref:
        raise ValueError("the reference has no text in this range")
    words = jiwer.process_words(ref, hyp or "<empty>")
    chars = jiwer.process_characters(ref, hyp or "<empty>")
    ref_words = len(ref.split())
    return {
        "ref_chars": len(ref.replace(" ", "")),
        "ref_words": ref_words,
        "hyp_words": len(hyp.split()),
        "cer": round(chars.cer, 4),
        "wer": round(words.wer, 4),
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
        "deletion_rate": round(words.deletions / ref_words, 4),
        "repeated_5grams": repeated_ngrams(hyp.split()),
        "script_share": script_share(hypothesis, language),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="score", description=__doc__.split("\n")[0])
    p.add_argument("--ref", required=True, type=Path, help="corrected transcript")
    p.add_argument(
        "--hyp",
        required=True,
        type=Path,
        action="append",
        help="machine transcript; repeat to compare several",
    )
    p.add_argument("--lang", default=None, help="ka, ar, or none for generic")
    p.add_argument("--from", dest="start", default=None, help="e.g. 0 or 1:30")
    p.add_argument("--to", dest="end", default=None, help="e.g. 13:57")
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="append the numbers to this CSV (no text)",
    )
    p.add_argument(
        "--show-layout",
        action="store_true",
        help="print the shape of each file's first lines (9 = digit, a = "
        "letter; no text) and how many lines carry a time, then stop",
    )
    args = p.parse_args(argv)

    if args.show_layout:
        for path in [args.ref, *args.hyp]:
            raw = (
                [text for text, _ in docx_lines(path)]
                if path.suffix.lower() == ".docx"
                else path.read_text(encoding="utf-8-sig").splitlines()
            )
            lines = read_lines(path)
            timed = sum(1 for t, _ in lines if t is not None)
            print(f"{path.name}: {len(raw)} lines, {timed} with a time")
            for line in [r for r in raw if r.strip()][:12]:
                print(f"    {layout_of(line)}")
        return 0

    start, end = parse_time(args.start), parse_time(args.end)
    try:
        ref_lines = read_lines(args.ref)
    except OSError as exc:
        print(f"Reference: {exc}", file=sys.stderr)
        return 2
    if (start is not None or end is not None) and not has_times(ref_lines):
        # A corrected file whose timestamps were removed: score all of it,
        # and cut only the machine transcripts to the range (the reference
        # is taken to cover exactly that range).
        print(
            f"Reference has no timestamps: all of it is used; the range "
            f"applies to the machine transcripts only ({len(ref_lines)} lines).",
            file=sys.stderr,
        )
        reference = select(ref_lines, None, None)
    else:
        reference = select(ref_lines, start, end)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for hyp_path in args.hyp:
        try:
            hypothesis = select(read_lines(hyp_path), start, end)
            row = score(reference, hypothesis, args.lang)
        except (OSError, ValueError) as exc:
            print(f"{hyp_path.name}: {exc}", file=sys.stderr)
            continue
        rows.append(
            {
                "computed_at": now,
                "language": args.lang or "",
                "reference": args.ref.name,
                "hypothesis": hyp_path.name,
                "from": args.start or "",
                "to": args.end or "",
                **row,
            }
        )

    header = f"{'hypothesis':40} {'CER':>6} {'WER':>6} {'del%':>6} {'S':>5} {'D':>5} {'I':>5} {'loops':>5} {'script':>6}"
    print(
        f"Reference {args.ref.name}: {rows[0]['ref_words'] if rows else 0} words"
        f" ({args.lang or 'generic'}, {args.start or 'start'} to {args.end or 'end'})"
    )
    print(header)
    for r in rows:
        share = "" if r["script_share"] is None else f"{r['script_share']:.0%}"
        print(
            f"{r['hypothesis'][:40]:40} {r['cer']:6.1%} {r['wer']:6.1%} "
            f"{r['deletion_rate']:6.1%} {r['substitutions']:5d} {r['deletions']:5d} "
            f"{r['insertions']:5d} {r['repeated_5grams']:5d} {share:>6}"
        )
    if args.csv and rows:
        new = not args.csv.exists()
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            if new:
                writer.writeheader()
            writer.writerows(rows)
        print(f"Numbers appended to {args.csv}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())

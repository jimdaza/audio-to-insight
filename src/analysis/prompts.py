"""The prompt library. Versioned: every .qdpx and every record holds
PROMPT_VERSION and the full text of these prompts, so a run can be reported
and repeated exactly.

Change a prompt -> bump PROMPT_VERSION. Never edit a released version in
place; results produced with it must stay attributable.

One prompt for all coding (owner, 2026-10-31): `coding-1`, made for the
coding evaluation (2026-10-30), is the run's too. The retired kickstart's
`kickstart-v1` (English text only, quotes of one to three sentences) is in
git history. coding-1 works for a transcript in any
language: theme names and definitions in English (so codings of an
interview in its own language and in English can be compared), quotes
verbatim in the transcript's own language, from one line.
"""

from __future__ import annotations

PROMPT_VERSION = "coding-1"

NO_CONTEXT = "a qualitative interview study"

SYSTEM = """\
You assist a qualitative health researcher. The text is a de-identified
interview transcript in {language}, from {context}. Your job is a first-pass,
inductive thematic coding that a human researcher will review, correct and
extend. Stay close to what participants actually say; do not interpret beyond
the text, diagnose, or judge. Write theme names and definitions in English.
Answer with one JSON object only."""

CODE = """\
Read this {part} and propose themes that appear in it.

Return JSON of exactly this shape:
{{
  "summary": "2-3 sentences in English: what this {part} is about",
  "themes": [
    {{
      "name": "short theme name in English, 2-5 words",
      "definition": "one sentence in English: what belongs under this theme",
      "quotes": ["verbatim excerpt", "..."]
    }}
  ]
}}

Rules:
- At most {max_themes} themes; fewer is fine.
- Every quote must be copied EXACTLY from ONE line of the transcript,
  character for character, in the transcript's own language: never
  translated, paraphrased, shortened with "...", or joined across lines.
  Leave out the timestamp and the speaker label at the start of the line.
- Quote what participants say; quote an interviewer only when the question
  is needed to understand the answer.
- No theme without at least one quote.

Transcript:
<<<
{text}
>>>"""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "themes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "definition": {"type": "string"},
                    "quotes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "definition", "quotes"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "themes"],
    "additionalProperties": False,
}


CONSOLIDATE = """\
Below are candidate themes proposed for separate excerpts of interviews from
one study. Many overlap or mean the same thing. Merge them into a coherent
codebook of at most {max_codes} codes.

Return JSON of exactly this shape:
{{
  "codes": [
    {{
      "name": "code name, 2-5 words",
      "definition": "one sentence",
      "merges": ["candidate name", "..."]
    }}
  ]
}}

Rules:
- Every candidate name below must appear in exactly one "merges" list,
  spelled exactly as given.
- Keep distinct ideas apart; merge only true overlaps.

Candidates (name: definition):
{candidates}"""


def library() -> str:
    """Every prompt, for the .qdpx memos and the records."""
    return (
        f"PROMPT_VERSION: {PROMPT_VERSION}\n\n--- SYSTEM ---\n{SYSTEM}\n\n"
        f"--- CODE ---\n{CODE}\n\n--- CONSOLIDATE ---\n{CONSOLIDATE}\n"
    )

"""The one coding engine (analysis/coding.py; owner, 2026-10-31), end to
end with a scripted model, composed as coding in the run composes it:
invented quotes are rejected, real ones coded, themes merged, nothing
lost, everything recorded, every answer kept. (These tests were the
kickstart's; the kickstart was retired on 2026-10-31, its engine stays.)

Pins: the prompt is coding-1; the model reads the timestamped lines, never
the DOCX header; the reviewer is the first user; a stopped run goes on
without asking twice; one row in state/coding.jsonl with numbers only."""

from __future__ import annotations

import json
import zipfile
from xml.etree import ElementTree as ET

from test_translate import _transcript

from analysis import coding, prompts
from analysis.qdpx import NS
from audio_to_insight import llm

DOC_A = [
    ("SPEAKER_00", 1, 4, "How did you find care?"),
    (
        "SPEAKER_01",
        5,
        9,
        "The NGO helped me find a doctor. Without them I had nothing.",
    ),
    ("SPEAKER_01", 9, 12, "At the clinic nobody spoke Arabic, so I left."),
]
DOC_B = [
    ("SPEAKER_01", 1, 5, "My cousin translated at the hospital. The nurse was kind."),
]


class ScriptedClient:
    model, base_url, local = "gemma-test", "http://127.0.0.1:11434", True

    def __init__(self, consolidate=None, fail_chunk_of=None, limit=False):
        self.calls, self.seconds = 0, 0.0
        self.prompt_tokens = self.completion_tokens = 0
        self.details = {"digest": "abc123def456"}
        self.consolidate_answer = consolidate
        self.fail_chunk_of = fail_chunk_of
        self.limit = limit
        self.prompts = []

    def settings(self):
        return {"backend": "ollama", "model": self.model, "thinking": "off"}

    def chat_json(self, system, user, schema=None):
        self.calls += 1
        self.prompts.append((system, user, schema))
        if user.startswith("Below are candidate themes"):
            if self.consolidate_answer is None:
                raise llm.LLMError("down")
            return self.consolidate_answer
        if self.limit:
            raise llm.RateLimited("the server's usage limit is reached")
        if self.fail_chunk_of and self.fail_chunk_of in user:
            raise llm.LLMError("timeout")
        if "NGO" in user:
            return {
                "summary": "Finding care through an NGO.",
                "themes": [
                    {
                        "name": "NGO support",
                        "definition": "Help from NGOs",
                        "quotes": [
                            "The NGO helped me find a doctor.",
                            "The NGO paid for my medicine.",  # invented
                        ],
                    },
                    {
                        "name": "Language barriers",
                        "definition": "Not understood in care",
                        "quotes": ["At the clinic nobody spoke Arabic, so I left."],
                    },
                ],
            }
        return {
            "summary": "Family as interpreters.",
            "themes": [
                {
                    "name": "Informal interpreting",
                    "definition": "Relatives translate",
                    "quotes": ["my cousin translated at the hospital."],
                },
                {"name": "No quotes theme", "definition": "x", "quotes": []},
            ],
        }


def code(paths, client, out, reviewer="J", context=prompts.NO_CONTEXT):
    """The engine as coding in the run uses it: read, code, merge, write
    the .qdpx, one row. A used-up limit stops it; what was coded stays."""
    transcripts = {
        p.stem: coding.read_transcript(p, p.stem, "english") for p in sorted(paths)
    }
    one = coding.Run(client.model, "chunks", "english")
    coder = coding.Coder(client, out.parent / f".{out.name}.results", context)
    stopped = None
    try:
        coding.code_run(coder, one, list(transcripts.values()))
        coding.merge_themes(coder, one)
    except llm.RateLimited as exc:
        stopped = str(exc)
    row = coding.run_row(one, transcripts)
    record = {
        "created": "2026-10-31T12:00:00+00:00",
        "context": context,
        "prompt_version": prompts.PROMPT_VERSION,
        "model": client.model,
        "model_details": client.details,
        "stopped": stopped,
        **row,
    }
    docs, codes = coding.documents(one, transcripts)
    coding.write_project(
        out,
        name="AI coding",
        coder=f"AI-{client.model}",
        reviewer=reviewer,
        category=f"AI suggestions ({client.model}, {prompts.PROMPT_VERSION})",
        docs=docs,
        codes=codes,
        note="First-pass inductive coding, to be reviewed. Not analysis results.",
        record=record,
    )
    coding.record_rows([row], record, "run")
    return one, record


def make_inputs(tmp_path):
    folder = tmp_path / "Translated"
    folder.mkdir()
    for name, segments in (
        ("ID1_REC001_transcript", DOC_A),
        ("ID2_REC001_transcript", DOC_B),
    ):
        made = _transcript(tmp_path, segments, language="en", name=name)
        made.rename(folder / f"{name}_TRANSLATED.docx")
    return sorted(folder.glob("*.docx"))


def parse(out):
    with zipfile.ZipFile(out) as zf:
        root = ET.fromstring(zf.read("project.qde"))
        texts = {
            n.split("/")[1]: zf.read(n).decode("utf-8")
            for n in zf.namelist()
            if n.startswith("Sources/")
        }
    return root, texts


def q(tag):
    return f"{{{NS}}}{tag}"


def coded(root, texts):
    codes = {c.get("guid"): c.get("name") for c in root.iter(q("Code"))}
    result = []
    for src in root.iter(q("TextSource")):
        text = texts[src.get("plainTextPath").split("//")[1]]
        for sel in src.findall(q("PlainTextSelection")):
            ref = sel.find(q("Coding")).find(q("CodeRef")).get("targetGUID")
            s, e = int(sel.get("startPosition")), int(sel.get("endPosition"))
            result.append((src.get("name"), codes[ref], text[s:e]))
    return sorted(result)


MERGE = {
    "codes": [
        {
            "name": "Language and interpreting",
            "definition": "Language barriers and who bridges them",
            "merges": ["Language barriers", "Informal interpreting"],
        },
        {
            "name": "NGO support",
            "definition": "Help from NGOs",
            "merges": ["NGO support"],
        },
    ]
}


def test_end_to_end_with_merging(tmp_path):
    client = ScriptedClient(consolidate=MERGE)
    out = tmp_path / "kick.qdpx"
    one, record = code(
        make_inputs(tmp_path), client, out, reviewer="Jimmy", context="a pilot study"
    )
    root, texts = parse(out)
    assert coded(root, texts) == [
        (
            "ID1_REC001_transcript_TRANSLATED",
            "Language and interpreting",
            "At the clinic nobody spoke Arabic, so I left.",
        ),
        (
            "ID1_REC001_transcript_TRANSLATED",
            "NGO support",
            "The NGO helped me find a doctor.",
        ),
        (
            "ID2_REC001_transcript_TRANSLATED",
            "Language and interpreting",
            "My cousin translated at the hospital.",
        ),
    ]
    assert one.quotes_proposed == 4 and one.quotes_located == 3
    assert [r["quote"] for r in one.rejected] == ["The NGO paid for my medicine."]
    # The evaluation's prompt and schema; the study context in the system prompt.
    system, user, schema = client.prompts[0]
    assert "a pilot study" in system and "in English" in system
    assert schema == prompts.SCHEMA and prompts.PROMPT_VERSION == "coding-1"
    # The timestamped lines, never the DOCX header.
    assert "[00:00:05 - 00:00:09]" in user and "Language detected" not in user
    assert record["model_details"] == {"digest": "abc123def456"}
    assert record["prompt_version"] == "coding-1"
    assert record["quotes_rejected"] == 1
    memo = root.find(q("Description")).text
    assert "Not analysis results" in memo and "coding-1" in memo
    assert record["codes"] == 2
    users = [u.get("name") for u in root.iter(q("User"))]
    assert users[0] == "Jimmy"  # QualCoder's current coder after import


def test_consolidation_failure_loses_nothing(tmp_path):
    out = tmp_path / "kick.qdpx"
    code(make_inputs(tmp_path), ScriptedClient(consolidate=None), out)
    root, texts = parse(out)
    names = sorted({name for _, name, _ in coded(root, texts)})
    assert names == ["Informal interpreting", "Language barriers", "NGO support"]


def test_dropped_candidates_keep_their_own_name(tmp_path):
    client = ScriptedClient(
        consolidate={"codes": [{"name": "NGO", "merges": ["NGO support"]}]}
    )
    out = tmp_path / "kick.qdpx"
    code(make_inputs(tmp_path), client, out)
    root, texts = parse(out)
    names = sorted({name for _, name, _ in coded(root, texts)})
    assert names == ["Informal interpreting", "Language barriers", "NGO"]


def test_failed_chunk_is_counted_not_fatal(tmp_path):
    client = ScriptedClient(consolidate=None, fail_chunk_of="cousin")
    out = tmp_path / "kick.qdpx"
    one, _ = code(make_inputs(tmp_path), client, out)
    assert one.failed == 1 and one.documents == 2
    root, texts = parse(out)
    assert {doc for doc, _, _ in coded(root, texts)} == {
        "ID1_REC001_transcript_TRANSLATED"
    }


def test_a_second_run_asks_nothing_again(tmp_path):
    paths = make_inputs(tmp_path)
    out = tmp_path / "kick.qdpx"
    code(paths, ScriptedClient(consolidate=MERGE), out)
    again = ScriptedClient(consolidate=MERGE)
    one, _ = code(paths, again, out)
    assert again.calls == 0 and one.reused > 0


def test_a_used_up_limit_stops_and_keeps_what_was_coded(tmp_path):
    out = tmp_path / "kick.qdpx"
    _, record = code(make_inputs(tmp_path), ScriptedClient(limit=True), out)
    assert "usage limit" in record["stopped"] and out.exists()


def test_one_row_with_numbers_only(tmp_path):
    from audio_to_insight.config import home_dir

    code(make_inputs(tmp_path), ScriptedClient(consolidate=MERGE), tmp_path / "k.qdpx")
    rows = (home_dir() / "state" / coding.LOG_NAME).read_text().splitlines()
    row = json.loads(rows[-1])
    assert row["tool"] == "run" and row["prompt_version"] == "coding-1"
    assert "git_tag" in row and "runtime" in row  # bench.provenance
    assert "NGO" not in rows[-1] and "cousin" not in rows[-1]

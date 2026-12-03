# AI coding

A first-pass, AI-pre-coded project for QualCoder (or MAXQDA), made from the
translated transcripts. It is a starting point, not analysis: a person
reviews, renames, merges and deletes every suggestion.

```
Translated/*_TRANSLATED.docx (and corrected English interviews)   (read only)
   -> the timestamped lines (never the DOCX header), in chunks of
      about 6,000 characters (or the whole interview: mode whole)
   -> per chunk, a model proposes a summary and themes,
      each with verbatim quotes from one line
   -> every quote is looked up in the real text; quotes that are not
      really there are rejected and counted, never coded
   -> one more call merges overlapping themes into a codebook
   -> Analysis/AI_Coding/AI_coding_<date>.qdpx
      -> QualCoder: Project > Import > REFI-QDA project
```

Code: `src/analysis/coding.py`, one engine for both uses below, prompt
`coding-1`. (The by-hand "kickstart" was retired on 2026-10-31: the run
and the evaluation cover it.)

## Two ways to use it

1. **In every run, by itself** (docs/MANUAL.md A4b): each translated (and
   corrected English) transcript is coded once per model, prompt and mode,
   and a new `.qdpx` is written into the project's `Analysis/AI_Coding/`
   whenever one was added. It needs a coding model (below). `make code` does
   only this step.
2. **`make coding-eval`**, to choose that model: several models, whole or in
   chunks, the interview's own language against its English translation,
   on 3 to 5 interviews in a folder on this Mac. It writes one `.qdpx` per
   model and mode, a CSV and a record; nothing goes to Nextcloud.

```bash
make coding-eval DIR="<folder with _CORRECTED and _TRANSLATED files>" \
  MODELS="model-1 model-2" CONTEXT="the research question"
```

The service is this computer's (chosen at `make setup` or `make service`: the DKFZ API,
Blablador or a model in Ollama); `BACKEND=` names another. The chosen
coding model goes into `coding_model` in `config/services.yaml` (every
computer on that service) or `coding: {model: ...}` in config.yaml (this
computer only).

- The reviewer (`coding: {reviewer: "Your Name"}`, `REVIEWER=`) is listed
  first in the file, because QualCoder makes the first user its current
  coder on import; your own coding is then never saved under the AI's name.
- The study context (one line: the marker's `coding_context`, or
  `CONTEXT=`) is used in the prompt; without it, "a qualitative interview
  study".
- Every answer is kept (in `Analysis/AI_Coding/.results/` for the run,
  beside the output for the evaluation): a stopped run goes on without
  asking the model twice. It holds interview text: never in git.

## What you get in QualCoder

- One document per transcript, with an "AI summary (unreviewed)" memo.
- A category "AI suggestions (<model>, <prompt version>)" holding the AI's
  codes, each with a one-line definition.
- Coded passages owned by the coder "AI-<model>", apart from human coding.
  QualCoder's coder comparison can then measure agreement between the AI and
  a human on the same documents.
- The project memo: the full run record and prompt library.

## The guarantees

- **Only real text is coded.** A quote is located exactly, or after
  normalising case, whitespace and typographic quotes (and what Arabic and
  Persian writing leaves optional); nothing fuzzier. Invented or paraphrased
  quotes are rejected and counted.
- **One way to ask a model.** The pipeline's one client
  (`src/audio_to_insight/llm.py`), the same as translation's: temperature 0,
  seed 42, a JSON answer held to a schema, thinking off, Ollama with a
  16,384-token context, the model checked before any text is sent. No
  automatic fallback from one service to another.
- **Reproducible.** The exact model (and the model behind an alias, or
  Ollama's digest), the prompt version and full prompt text, the settings
  and a SHA-256 of every input are recorded in the project memo; one row of
  numbers per run in `state/coding.jsonl`, with the commit and release tag.
- **Nothing in git.** `.qdpx` and `.qde` files hold interview text; git and
  the pre-commit hook refuse them.

## For the thesis

- The rejected-quote rate is itself a result: how often the model claims text
  that is not there.
- Compare with a human by coding the same documents by hand in QualCoder and
  using its coder comparison.
- Change a prompt only by bumping `PROMPT_VERSION` in
  `src/analysis/prompts.py`, so every result stays attributable.

# QualCoder with a local model or Blablador

AI-assisted coding happens in QualCoder, on a researcher's computer. Its AI
features are pointed at a **local model in Ollama** on that computer, so no
transcript text leaves it, or at **Blablador**, whose models run on FZJ
infrastructure within Helmholtz (allowed by the owner's decision of
2026-10-08).

Every run prepares a first-pass, AI-pre-coded project in the background
(`Analysis/AI_Coding/`), to import into QualCoder: see docs/ANALYSIS.md.

---

## Where it sits

```
  audio-to-insight (on a Mac)             QualCoder (on your desktop)
  ---------------------------             ---------------------------
  transcribe, export DOCX,     ------>    reviewer corrects and
  upload to Working_On                    de-identifies the DOCX
                                                   |
                                          renames it ..._CORRECTED
                                                   |
                                          translator translates it,
                                          saves it in Translated
                                                   |
                                          import into QualCoder
                                                   |
                                          AI-assisted coding
                                                   |
                                    local model in Ollama (default)
                                    Blablador (FZJ), only deliberately
```

The pipeline's job ends when the DOCX reaches `Working_On/`. Everything after
that is human and QualCoder.

---

## Only import translated documents

Import from `Translated/`, and only from there.

- Never from `AI_Backup/` or `Working_On/`. This matters most: see below.
- Not the `_CORRECTED` files in `Working_On/` either. Those are reviewed but
  not yet translated, so coding them would mix languages and stages in one
  QualCoder project.

Raw ASR output has not been through correction, so it still
contains names, places and dates exactly as spoken. The reviewed document has
had those replaced with study codes. Since the review step **is** the
de-identification control for this study, importing unreviewed text would send
unredacted interview content to Juelich.

Nothing in QualCoder enforces this. It is a habit, and it is the habit that
matters most.

---

## Configuring QualCoder

QualCoder's AI features use an OpenAI-compatible API. Both Ollama and
Blablador provide one.

**Default: a local model in Ollama.** Install Ollama (https://ollama.com),
pull the model (`ollama pull <tag>`; `ollama list` shows what is installed),
then in QualCoder's AI settings:

| Field | Value |
|---|---|
| API base URL | `http://localhost:11434/v1` |
| API key | any non-empty text (Ollama ignores it) |
| Model | the Ollama tag, exactly as `ollama list` shows it |

Nothing leaves the computer. Record the model tag and its digest
(`ollama list`) in the methods section.

**Blablador.** In QualCoder's AI settings:

| Field | Value |
|---|---|
| API base URL | `https://helmholtz-blablador.fz-juelich.de/api/v1` |
| API key | your Blablador key |
| Model | one of Blablador's models |

Get a key from the Blablador web interface with your Helmholtz AAI login.

Keep the key out of anything shared. QualCoder stores it in its own settings,
not in this repository.

---

## Blablador's hosting

Blablador serves several models. The owner's decision (2026-10-08): they run
on FZJ infrastructure within Helmholtz, so Blablador is allowed. The questions
to HIFIS and the DPO stay listed in `docs/DATA-PROTECTION.md` until their
answers are recorded.

---

## What is not logged

An earlier design had the pipeline make the coding calls itself, with an
append-only egress log recording a hash of every payload sent. That design was
dropped once QualCoder took over the coding step.

The consequence, stated plainly so it is not discovered later: **transcript text
leaving via QualCoder is not logged by anything in this project.** If you need an
audit trail of what was sent to Blablador, QualCoder would have to provide it,
or the coding step would have to move back into the pipeline.

This is worth one sentence in the ethics file. It is a gap in instrumentation,
not a breach: the transfer itself is approved.

---

## A practical note on languages

Interviews are in German, Spanish and sometimes Guarani. Coding quality from any
LLM will be noticeably better on German and Spanish than on Guarani, and on
translated English better still.

This workflow codes the translated text, not the original. Say so in the
methods section, because it changes what the model actually saw: translation
is an interpretive step between the interview and the codes, and the model
never sees the original language.

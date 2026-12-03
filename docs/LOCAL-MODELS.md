# Local translation models: what can run, and what to try

For a Mac with Apple Silicon (M1 or later): Ollama runs the model on its
GPU through Metal. Not on an Intel Mac and not on the Linux VM; `make
setup` offers it only where it runs (option "a model on this Mac").

A living list (owner's request, 2026-10-30: keep it updated). Each entry
names the Ollama model to pull and where it fits. Update it when a model
is tried, when a new one appears, or when a tag changes; the date of every
check is in the tables.

**The rule for a candidate** (owner, 2026-10-30: one way to translate,
consistent and robust): an instructed model that follows our translate-4
rules and answers in our JSON format, exactly as GLM 5.3 Flash does on the
DKFZ API, with thinking off. The same windows, the same checks, the same
DOCX. And one model for every language of a study, as on the API.
Translation-only models (TranslateGemma, Hunyuan-MT, MiLMMT-46) take no
rules, so they are **not** candidates, however good their benchmarks.

**How a candidate is judged:** the same three interviews and the same 105
lines, scored blind as in the comparison of 2026-10-28/29 (GLM 5.3 Flash
with translate-4: 91.3; DeepL: 86.6), plus seconds per line and lines lost
or flagged. The decision rule is the owner's, set before looking.

**How to run them:** docs/MANUAL.md, A4 (`make translate-compare`). Ollama
records each model's exact build (digest, quantization); the rows in
`state/translation.jsonl` keep it.

## What fits: the GPU gets about three quarters of the memory

macOS lets the GPU use only about 74 to 84% of a Mac's memory, so a 16 GB
MacBook has about 12 GB for a model and a 24 GB one about 18 GB, and the
context (16,384 tokens here) needs some of that too. A model larger than
that spills to the CPU and slows to a crawl. Weights below are Ollama's
default 4-bit; 8-bit is about twice that (the owner's 8-bit decision of
2026-10-27 then fits only the smaller models). Translate when nothing else
is running: not during a transcription.

## Candidates (instructed, many languages, thinking can be switched off)

| Model | Pull | Maker, licence | Languages | 4-bit weights | 16 GB | 24 GB | Checked |
|---|---|---|---|---|---|---|---|
| Gemma 4 E4B | `gemma4:e4b` | Google, Apache 2.0 | 140+ | ~4.5 GB | yes, 8-bit too | yes | 2026-10-30, not tried |
| Gemma 4 12B | `gemma4:12b` | Google, Apache 2.0 | 140+ | ~6.7 GB | yes (4-bit) | yes, 8-bit tight | 2026-10-30, not tried |
| Qwen 3.5 4B / 9B (the newest small Qwen) | `qwen3.5:4b`, `qwen3.5:9b` | Alibaba, Apache 2.0 | 200+ claimed | ~3.3 / ~6.6 GB | yes; 9B 8-bit tight | yes, 8-bit | 2026-10-30, not tried |
| Qwen 3 8B / 14B (the generation before) | `qwen3:8b`, `qwen3:14b` | Alibaba, Apache 2.0 | 100+ | ~5 / ~9 GB | yes; 14B tight | yes | 2026-10-30, not tried |
| Ministral 3 8B / 14B | `ministral-3:8b`, `ministral-3:14b` (instruct, not reasoning) | Mistral, Apache 2.0 | 40+, Arabic among them | ~5 / ~9 GB | 8B yes; 14B tight | yes | 2026-10-30, not tried |
| Aya Expanse 8B | `aya-expanse:8b` | Cohere, CC-BY-NC (research use) | 23: Arabic, Turkish, Persian among them | ~5 GB | yes | yes, 8-bit | 2026-10-30, not tried; from 2024 |
| Tiny Aya Global 3.35B | `hf.co/CohereLabs/tiny-aya-global-GGUF` (no official Ollama tag) | Cohere, CC-BY-NC | 70 | ~2.5 GB | yes | yes | 2026-10-30, not tried; 8k context: use WINDOW=20 |
| Apertus 8B | a GGUF from Hugging Face (no official Ollama tag; the repo to be confirmed) | Swiss AI (ETH, EPFL), Apache 2.0, fully open data | 1,800+ | ~5 GB | yes | yes | 2026-10-30, not tried; the most languages, Georgian likely |
| Gemma 4 26B (MoE, ~4B active) | `gemma4:26b` | Google, Apache 2.0 | 140+ | ~14.4 GB | no | yes, tight | 2026-10-30, not tried |
| Mistral Small 3.x 24B | `mistral-small` | Mistral, Apache 2.0 | many | ~14 GB | no | yes, tight | 2026-10-30, not tried |
| Muse Glimmer 30B | tag on ollama.com (Meta names Ollama as a partner) | Meta, Apache 2.0 | (built for agents) | <20 GB with its drafter | no | very tight | 2026-10-30, not tried; released 2026-08 |

Suggested order. **16 GB:** Gemma 4 E4B, Qwen 3.5 9B, Ministral 3 8B,
Aya Expanse 8B, then Gemma 4 12B and Qwen 3 14B. **24 GB:** the same, at
8-bit where it fits, then Gemma 4 26B and Mistral Small. Apertus and Tiny
Aya once their GGUF repositories are confirmed (an unofficial upload is
recorded by digest, but who made it is unknown).

## For one language only: references, not candidates

A study with Arabic interviews could compare against a model built for
Arabic, but using it would mean two translators in one study, against the
one-model rule. So these are measured, if at all, as a reference:

| Model | Pull | Note |
|---|---|---|
| Falcon-H1-Arabic 7B (TII) | `hf.co/tiiuae/Falcon-H1-Arabic-7B-Instruct-GGUF` | Arabic dialects (Gulf, Levantine, North African, Egyptian), 18 languages; a hybrid Mamba model; TII's own leaderboard claims |
| Jais 2 8B Chat (Inception, MBZUAI) | `hf.co/inceptionai/Jais-2-8B-Chat-GGUF` (gated) | Arabic and English; its own benchmark claims |

## Not candidates, and why

| Model | Why not |
|---|---|
| Qwen 3.6, 3.8 | no small dense model: 27B (~17-18 GB) and 35B-A3B (~21 GB) exceed even the 24 GB Mac's GPU share; Qwen 3.7 is API-only |
| NVIDIA Nemotron Nano 9B v2, Nemotron 3 Nano 4B / 30B-A3B | officially English, German, Spanish, French, Italian, Japanese (and a few more): no Arabic, Turkish or Persian in the instructed model |
| gpt-oss 20B (OpenAI) | its reasoning cannot be switched off, only lowered (our rule: thinking off); ~13 GB, so 24 GB only; nothing published on its translation |
| GLM 4.7 Flash (30B-A3B) | ~19 GB at 4-bit: over the 24 GB Mac's GPU share (GLM 5.3 Flash on the DKFZ API is the default anyway) |
| TranslateGemma, Hunyuan-MT / HY-MT1.5, MiLMMT-46, Seed-X | translation-only: no rules, plain-text answers |
| Muse Spark Open (Meta, 816B MoE) | needs hundreds of GB of memory |
| Phi-4, Granite 4, Liquid LFM3, SmolLM, OLMo | no evidence of good Arabic, Persian or Turkish |
| EuroLLM 9B | Arabic and Turkish yes, no Persian; no official Ollama build; possible later |
| Any `...cloud` model in Ollama | runs on ollama.com: refused by the pipeline |

## Sources (checked 2026-10-30)

- Ollama and MLX: <https://ollama.com/blog/mlx>; 16/24 GB Macs:
  <https://stridenote.net/ollama-mlx-merger-2026/>; the GPU's share of
  memory: <https://localairig.pages.dev/models/qwen3-6-35b-a3b-setup-guide/>
- Gemma 4: <https://gemma4.org/gemma-4-model-sizes>,
  <https://leetllm.com/blog/run-gemma4-local-ollama>
- Qwen: <https://ollama.com/library/qwen3.5>, <https://ollama.com/library/qwen3>,
  <https://insiderllm.com/guides/qwen-models-guide/>,
  <https://www.systemdesign.academy/explained/qwen-3-8>,
  <https://www.betterclaw.io/blog/qwen-3-7-ollama-honest-review>
- Mistral: <https://mistral.ai/news/mistral-3/>,
  <https://ollama.com/library/ministral-3>, <https://arxiv.org/abs/2601.08584>,
  <https://ollama.com/library/mistral-small>
- Cohere: <https://ollama.com/library/aya-expanse>,
  <https://docs.cohere.com/docs/tiny-aya>,
  <https://techcrunch.com/2026/02/17/cohere-launches-a-family-of-open-multilingual-models/>
- Apertus: <https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509>,
  <https://heise.de/-10629547>
- Meta: <https://dev.meta.ai/models/muse-glimmer>,
  <https://huggingface.co/meta-models/Muse-Glimmer-30B>,
  <https://techcrunch.com/2026/10/15/meta-launches-an-open-weight-model-that-runs-on-macs/>
- NVIDIA: <https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2>,
  <https://ollama.com/library/nemotron-3-nano>
- gpt-oss: <https://willitrunai.com/blog/gpt-oss-20b-vram-requirements>
- GLM 4.7 Flash: <https://ollama.com/library/glm-4.7-flash/tags>
- Arabic: <https://falconllm.tii.ae/falcon-h1-arabic.html>,
  <https://huggingface.co/inception42/Jais-2-8B-Chat-GGUF>,
  <https://www.promptquorum.com/local-llms/best-arabic-local-llms-2026>
- EuroLLM: <https://arxiv.org/abs/2506.04079>
- Translation-only models: <https://arxiv.org/abs/2602.11961>,
  <https://huggingface.co/tencent/Hunyuan-MT-7B>

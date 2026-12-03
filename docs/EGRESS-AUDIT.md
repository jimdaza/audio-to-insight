# What leaves the Mac: the egress audit

Audit of 2026-10-26, at the owner's request after pyannote's telemetry was
found. The rule since then: **no usage reports,
ever; once a model is on the Mac, nothing at all is sent.** New models are
still downloaded when a run needs one.

## 1. What was found

| What | Sent | Since | Now |
|---|---|---|---|
| **pyannote.audio 4 telemetry**, on by default, to `otel.pyannote.ai` | at every pyannote model load and every diarization: model and pipeline name, audio length in seconds, speakers asked for, pyannote version, a random session id. No audio, no text, no file names | pyannote 4, used here since 2026-10-08 (and by the predecessor script's environment). Every pipeline run with diarization, and every voice detection in GPU Whisper and WhisperX (it loads a pyannote model), and the try-outs (`make asr-trial`, `make lid`) | off (section 3) |
| Hugging Face update checks | at every model load, a request to huggingface.co per model: its name, library versions, the IP address; and the Hugging Face token with each request when `HF_TOKEN` was set | always | none once the model is on the Mac (section 3) |
| Homebrew analytics | at each `brew install` the installer ran: package name, macOS version, an anonymous id, to Homebrew | installation only | off for every brew call of the installer, `native.sh` and the Makefile |
| pyannote's paid cloud service (pyannoteAI) | nothing so far. pyannote builds whatever pipeline a model's `config.yaml` names and hands it the token; a cloud pipeline would upload the audio | a risk while the model came unpinned from Hugging Face's default branch | refused (section 3) |

Nothing else in any environment reports by default. No audio, transcript
or file name ever left the Mac through any of these.

**Ollama (2026-10-30), for the local translation model.** Installed and
updated by the owner, not pinned here. The pipeline talks to it on
127.0.0.1 only, refuses Ollama's cloud models (by name and by
`/api/show`), and records each model's digest and Ollama's version.
Ollama states it does not collect local prompts or answers; pulling a
model, its cloud features and the app's update check do reach ollama.com.
So: cloud features off (`OLLAMA_NO_CLOUD=1`, or `disable_ollama_cloud` in
`~/.ollama/server.json`), models pulled on purpose; nothing of an
interview is sent.

## 2. What may leave the Mac, all of it

| Connection | When | What |
|---|---|---|
| DKFZ Nextcloud (WebDAV) | every run with a Nextcloud project | the project folders: by design |
| huggingface.co | only to download a model not yet on the Mac | the model's name; the token only for the gated speaker model, and not at all with the speaker model pack |
| huggingface.co (token check) | `make setup` and `make doctor`, only without the speaker model pack | the token, to test it |
| download.pytorch.org | first use of an English, French, German, Spanish or Italian alignment model | the file's name |
| dl.fbaipublicfiles.com | first use of Omnilingual (Georgian) | the file's name |
| raw.githubusercontent.com | first word alignment (NLTK's sentence splitter) | the file's name |
| Homebrew, PyPI, GitHub (uv's Python), downloads.rclone.org | installing and `make update` | package names |
| GitHub | `make update` (git pull), for a GitHub copy | as any git pull |
| DKFZ API | translation: every run with a key translates the reviewed (`_CORRECTED`, de-identified) transcripts waiting; `make translate-folder` by hand; `make coding-eval` (reviewed and translated transcripts) | the lines of reviewed transcripts, by design and the owner's decision |
| The services in config/services.yaml (DKFZ API, Blablador, any other cleared there) | translation and AI coding | de-identified translated text, by design and the owner's decision |

A run on a Mac with every model present and a projects folder on the Mac
makes no connection at all.

## 3. What was changed

- **Every off switch, everywhere.** `scripts/privacy_env.sh` (sourced by
  `native.sh`, `asr_trial.sh` and `install.sh`) and, the same list, a
  `PRIVACY_ENV` block at the top of every Python runner and the try-out
  scripts, applied before any library is imported, however the process was
  started: `PYANNOTE_METRICS_ENABLED=false`, `OTEL_SDK_DISABLED=true` (a
  second lock on any OpenTelemetry sender), `HF_HUB_DISABLE_TELEMETRY=1`,
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` (the token only where the code passes it),
  `DO_NOT_TRACK=1`, `WANDB_MODE=disabled`, `HOMEBREW_NO_ANALYTICS=1`,
  `DISABLE_SAFETENSORS_CONVERSION=true` (2026-10-28: transformers otherwise
  asks Hugging Face, after every online model load, for a converted copy and
  downloads it in the background; it fetched a second 1.26 GB copy of the
  Arabic and Georgian alignment models, never used, since runs load
  `pytorch_model.bin` offline), and
  `PYANNOTEAI_API_KEY` removed.
- **Offline once a model is here.** Every runner starts with
  `HF_HUB_OFFLINE=1`: models load from the Mac, with no request. A model
  that is not there yet makes the runner stop with its own exit code (7,
  `missing_offline`), never a silently skipped step, and the pipeline runs
  that same step once more online, to fetch it (`transcribe._invoke`,
  `language_id.run`); checkpoints mean nothing is redone.
- **pyannote's cloud pipelines refused**, before any audio reaches them
  (`whisperx_runner.refuse_cloud_pipeline`), and never packed or loaded from
  a model pack (`modelpack`).
- **A test that fails on any unchecked package version**
  (`tests/test_no_telemetry.py`, `docs/egress-audited.txt`): a new package,
  or a new version of one, cannot enter a lock without being checked. The
  same tests keep every off switch in every file.

## 4. How the audit was done

1. Every pinned package of every environment (176 versions in the
   pipeline's five environments, 54 more in the try-outs) was listed from
   the locks.
2. The packages that do network work (huggingface_hub in all three
   versions used, transformers 4 and 5, whisperx, whispermlx, mlx-whisper,
   faster-whisper, pyannote.audio and its parts, pyannoteai-sdk, speechbrain,
   omnilingual-asr, fairseq2, nltk, lightning, torchmetrics,
   OpenTelemetry) were downloaded and read where they open connections or
   report: what is sent, when, and whether it is on by default.
3. Every other pure-Python package was downloaded and scanned for
   reporting libraries and network calls; each hit was read (all were
   documentation, dataset or demo code the pipeline never runs). The
   compiled numeric libraries (torch, numpy and their kin) were judged by
   their role.
4. Our own code and scripts: every network call listed (section 2).
5. The try-out environments (NeMo, Cohere, combined): checked for known
   reporting packages and their defaults, not read in full.

What an audit of source code cannot prove: what a compiled library does
inside, and what a future version does. The test in section 3 covers the
second; for the first, a network monitor (Little Snitch, or macOS's
`nettop`) during one run on the Mac is the direct check.

## 5. When a dependency changes

The test lists every version not checked yet. For each: download it
(`pip download --no-deps`), read where it opens connections or mentions
telemetry, analytics, tracking or an OpenTelemetry exporter, check what is
on by default, add an off switch to `scripts/privacy_env.sh` and every
`PRIVACY_ENV` if needed, and only then add the version to
`docs/egress-audited.txt`.

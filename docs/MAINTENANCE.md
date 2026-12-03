# Maintenance

For whoever keeps the pipeline working. Every place below holds one fact
that someone outside the project can change (DKFZ's IT, Blablador, a
package's authors, Apple); everything else is decided once and stays. A
fix is one place, then one check.

After any change, before pushing: `make test` and `make lint` (in a cloud
session or on the Mac). After merging, on the Mac: `make update`, then
`make doctor`, then `make demo` (the whole chain on two public readings).
Record the date and the source of every outside change in a comment where
it is made, and in the project's decision notes in the same commit.

## 1. The language-model services: config/services.yaml

One file for everything DKFZ's ITCF and Blablador decide. Nothing else in
the code names an address, a model or an alias (a test checks it; setup
reads the file with scripts/services.sh, and a test keeps its reading
equal to Python's). Two commands, neither sends interview text:

- `make services`: what the file says, and whether each service with a key
  agrees (the key works, the models are offered, the model behind an
  alias). `make doctor` runs the same check.
- `make services LIVE=1`: also sends one short invented German exchange
  (no interview text) through translation and coding on each service with
  a key, and checks the answers as a run does. The one check that sees a
  service change its behavior, not only its names: run it after any
  notice from ITCF or Blablador, and once a month.
- `make models` (`BACKEND=` for another service): every model the service
  offers, sorted into in use, usable, and refused with the reason (an
  alias it repoints, an old name, not a chat model, speech recognition,
  thinks with no known switch). The first place to look when a model
  disappears or a new one is announced.

| When | Change in services.yaml | Then |
|---|---|---|
| DKFZ renames or retires the translation model | `dkfz.translation_model` (the exact `dkfz/<model-name>`: `make models BACKEND=dkfz` lists them) | results name the model, so a new model is a new setup in the thesis data |
| DKFZ adds an alias it repoints (like `dkfz/text`) | add it to `dkfz.refused_aliases` | `make test` |
| DKFZ changes how names are written (as on 11.11.26) | `dkfz.name_prefix` and the models | `make services` |
| Blablador drops or repoints `alias-glm-5.3-flash` | `blablador.translation_model` (its stable choice: `alias-large`) | `make services` shows the model behind each alias |
| The coding model is chosen (`make coding-eval`) | the service's `coding_model` | every computer on that service codes with it |
| The local model is chosen (`make translate-compare`) | `ollama.translation_model` (and `coding_model`) | Macs set up with Ollama use it unless they named their own |
| A service's address changes | its `url` | `make services` |
| Limits change (requests or tokens a minute) | `limits` (information); `throttle` for how long to wait before stopping | nothing else: a 429 is read from the service's own answer |
| A key's rules change (expiry, where to get one) | `key_refused`, the hint shown when a key is refused | |
| A new model family to use with thinking off | one line in `thinking_off`, after a test (one short sentence, tokens with and without) | a model with no known switch is refused on DKFZ |
| A service offers a new non-chat model (embeddings, images) | a pattern in `not_chat` | |

Never remove `whisper` from `server_asr`: audio is transcribed on the
machine only (hard rule 1). A mistake in the file stops every command at
once with the line to fix, never halfway through a run.

**Another OpenAI-compatible service** (an institution's own API, a private
tool) is one entry, no code: copy the template at the end of the file, fill
it in, `make services`, `make models BACKEND=<name>`. `make setup` then
offers it, and translation, coding, the demo and `make coding-eval` take
it like DKFZ's and Blablador's. It needs the owner's data-protection
decision first, written into its `cleared` line (who, when, why; without
it the file is refused), and a note in docs/DATA-PROTECTION.md and
the decision notes. Before it is used for interviews, run `make demo
BACKEND=<name>` and translate one public file.

**Changing the model a service uses** is three levels, from narrow to wide:
`MODEL=...` for one command; `translation: {model: ...}` (or `coding:`) in
config.yaml for one computer; the service's `translation_model` or
`coding_model` here for every computer.

## 2. Package versions: requirements/

Every environment's direct pins are in `requirements/<env>.in`, every
version in `<env>.lock.txt` (the command to regenerate is in its header;
requirements/README.md). The Linux VM's locks follow the Mac's (`make
linux-locks`). A new version of any package must be checked for usage
reports first (docs/EGRESS-AUDIT.md, docs/egress-audited.txt), or
`tests/test_no_telemetry.py` fails. Update only for a reason (a security
fix, a bug that affects us, a needed feature), verify on the Mac with
`make demo` and the speech test, and tag before a run that produces thesis
data.

## 3. Tools and images

| What | Where | Note |
|---|---|---|
| rclone | `RCLONE_PIN` in scripts/native.sh, `PIN_RCLONE` and its SHA-256 in vm/Dockerfile | the same version on both |
| uv | `UV_VERSION` and `UV_SHA256` in vm/Dockerfile | |
| The VM's base image and Debian packages | `BASE` (by digest) and `DEBIAN_SNAPSHOT` in vm/Dockerfile | `sudo scripts/vm.sh build`, then `vm.sh rollback` if it misbehaves |
| Python on the VM | `PYTHON_PIPELINE`, `PYTHON_SIDE` in vm/Dockerfile | |
| NLTK's sentence splitter | `PUNKT_COMMIT`, `PUNKT_SHA256` in vm/Dockerfile | |
| The speaker model | `model-pack/` (`make model-pack`, once, with a Hugging Face token) | CC-BY-4.0, committed byte for byte |
| Homebrew's ffmpeg (Mac) | not pinned; recorded in every bench row | after a major version, check that decoding is unchanged (the 16 kHz copy byte for byte) |

## 4. Things that are not maintenance

Prompts (`translate-4`, `coding-1`) change only by decision: bump the
version in the same commit (`translate.PROMPT_VERSION`,
`analysis/prompts.py`), since results name it. The folder layout
(`layout.py`, then `make project-template`), the hard rules
and the engine route table are decisions, not upkeep.

## 5. Where the use cases differ

The same code runs everywhere. What differs is in three places:

| Place | What it holds |
|---|---|
| `src/audio_to_insight/platforms.py` | Mac or Linux VM: the speech engines' devices and precisions |
| `config/services.yaml` | the language-model services |
| `.env` (per computer, from `make setup`; the service alone from `make service`) | keys, Nextcloud or a local folder, the service chosen (`AUDIO_TO_INSIGHT_BACKEND`), a local model (`AUDIO_TO_INSIGHT_LOCAL_MODEL`) |

## 6. How a Mac is set up

Installing is docs/INSTALL.md. This is the background: where things live,
scheduled runs, several Macs, and the troubles the run report cannot name
(the rest are in docs/MANUAL.md, part D).

The pipeline runs on a **Mac with Apple Silicon** (M1 or later), directly
on macOS: pinned Python environments on the Mac itself, no Docker. Docker
is not an option there: the pinned packages have no linux/arm64 build
(torchcodec, which pyannote.audio 4 needs), and in Docker whisperx cannot
use Apple's Accelerate framework (it was several times slower). An Intel
Mac is refused at install (the packages have no Intel build).

### One folder for everything

Everything is in `~/audio-to-insight` (scripts/paths.sh), built from the
home folder so the same commands work for any user on any Mac, and outside
Documents, Desktop and Downloads (macOS keeps background jobs such as
`make schedule` out of those, and iCloud may copy them):

```
~/audio-to-insight/
  app/         the program and its settings (.env, config/); bash install.sh
               moves itself here, and keeps an older version as app-previous-*
  system/      everything installed, downloaded or produced:
    python/           the Python interpreters (managed by uv)
    venv/             the pipeline's pinned packages
    venv-lid/         language ID before transcription (VoxLingua107, Whisper)
    venv-whispermlx/  Whisper on the Apple GPU (MLX)
    venv-omnilingual/ Omnilingual ASR, for Georgian (Apple GPU)
    bin/              rclone, pinned (RCLONE_PIN in scripts/native.sh)
    models/           the speech and speaker models (about 15 GB)
    cache/            download caches
    staging/          a recording and its transcript while it is processed
    logs/             the pipeline log
    state/            bench.jsonl, translation.jsonl, coding.jsonl (thesis data)
    experiments/      the speech-engine try-outs (make lab)
    demo/             make demo's project and records, apart from state/
  workspace/   the projects kept on this Mac (setup option 2)
  README.txt, audio-to-insight.command (double-click: the menu)
```

Only Homebrew's `uv`, `ffmpeg` and `libsndfile` live outside it.
`AUDIO_TO_INSIGHT_TOP` moves the whole folder (set it in the shell before
every `make`), `AUDIO_TO_INSIGHT_HOME` moves `system/` alone. Keep it out
of iCloud "Desktop & Documents" and out of the Nextcloud client's folder:
`staging/` briefly holds interview audio. The program and `system/` must
not be inside each other; the scripts refuse that. An install from before
2026-10-26 moves into this layout once (`scripts/tidy_layout.sh`, run by
`bash install.sh` and `make update`).

`make update` rebuilds an environment only when its pins changed, and
`make run` refuses to start on an environment built from older pins.
Threads are whisperx's own default (`NATIVE_THREADS=` in `.env` to choose);
a WhisperX run on the CPU peaks at 12 to 13.5 GB of memory.

### Scheduled runs: `make schedule`

A launchd agent (`~/Library/LaunchAgents/de.dkfz.audio-to-insight.plist`)
starts one run each interval (`EVERY=`, minutes, default 60); the run does
what is waiting and exits, so nothing keeps running in between. launchd
never starts a second copy while one runs, and an interval missed while
the Mac slept runs once when it wakes. Runs happen only while someone is
logged in; on battery a run is skipped unless `BATTERY=1`. Output goes to
`system/logs/schedule.log` (kept under 5 MB). A scheduled run cannot ask
for anything: the speaker model pack (or the Hugging Face token in .env)
must be there, which `make schedule` checks. `make schedule-status` shows
the last runs; "Operation not permitted" there means the program sits in a
folder macOS protects (Documents, Desktop): System Settings, Privacy &
Security, Full Disk Access, "+", Cmd+Shift+G, `/bin/bash`, switch it on.

### Several Macs

Any number of Macs (and the VM) can run against the same projects with
nothing to configure: before a recording, a machine writes a lock note to
`Processing/<ID>/<recording>.lock`, reads it back a few seconds later and
goes ahead only if it is still its own (removed when done; ignored after
24 hours, as left over from a crash). Each machine leaves
`Processing/_machines/<computer>.txt`; a run report names one silent for
48 hours. Delete the file of a machine that is retired.

### Troubles the report cannot name

- **WebDAV answers 401**: a wrong app password (`make setup`). 404: the
  address is wrong; copy the WebDAV address again from Nextcloud's Files
  settings.
- **No projects found, or the wrong ones**: `make dry-run` starts with
  "Projects this run: ...". A project is missing when its folder has no
  `audio-to-insight.project` file, when the account cannot open it (share
  it with the account), or when it sits more than 4 folder levels deep
  (`nextcloud.discover_depth` in config/config.yaml).
- **"couldn't decrypt password" from rclone**: an old `make setup` wrote
  the app password into config/rclone.conf unobscured. The pipeline takes
  it from `.env`; delete the `pass = ...` line from rclone.conf.
- **A recording that failed 3 times**: fix the cause named in
  `Processing/<ID>/<recording>.failed.json`, then delete that file.

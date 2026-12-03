# audio-to-insight

Offline-first pipeline turning multilingual research interview audio into
reviewer-ready transcripts.

    audio  ->  transcript  ->  DOCX for human review  ->  back to Nextcloud

Correction and de-identification are human steps; every run then translates
the reviewed files with an open model (DKFZ's own API, Helmholtz Blablador, or
a model on the Mac), gives the translations a first AI coding pass into a
`.qdpx`, and people code in QualCoder or MAXQDA. `make demo` runs all of it on
two public-domain readings. **Installing: [docs/INSTALL.md](docs/INSTALL.md)** (what to get
first, then one command). **Using it: [docs/MANUAL.md](docs/MANUAL.md)** (the
whole workflow, with diagrams).

**Where it runs.** On Apple Silicon Macs, directly on macOS (no Docker),
with Whisper and Meta's Omnilingual ASR on the Apple GPU; and the same code
on a Linux server in Docker, CPU only (docs/VM.md).

Technical artifact of a ManagiDiTH MSc thesis at DKFZ division C170 (Policy and
Implementation Research for Cancer Prevention), built for the division's
qualitative interview studies.

Developed with the assistance of Claude (Anthropic).

---

## Why it exists

Manual transcription and translation is the binding constraint on how many
qualitative interviews a small team can actually analyze. Cloud transcription
would remove that constraint but is not available to us: the participants are
in vulnerable situations, and sending their audio to a commercial API would
breach GDPR and expose them to real risk.

So the pipeline runs locally, and the thesis measures whether it is good enough:
**precision, quality and efficiency against manual analysis.**

---

## Status

Pre-release, in use at DKFZ: transcription runs on a schedule for the
division's interview projects; translation and the AI coding pass are being
evaluated. Validation against manual analysis is part of the thesis and not
yet complete.

---

## Quick start

Follow **[docs/INSTALL.md](docs/INSTALL.md)**: Part A lists what to get first
(a Hugging Face token; Nextcloud details, or a folder on the Mac instead),
Part B is one command, `bash install.sh`, and every question it asks. The
code comes as a zip (`make bundle` on a Mac that has it) or from GitHub
(Part E). Everything goes into one folder, `~/audio-to-insight`: the
program in `app/`, what the installer builds in `system/`, and projects kept
on the Mac in `workspace/`. The installer offers to create the first project;
put the recordings in its `Recordings/` folder, then `make dry-run` and
`make run`.

### Everyday commands

Double-click `audio-to-insight.command` in `~/audio-to-insight`, or type
`make menu`: the everyday commands by number (run, dry run, translate a
file or folder, the demo, the check, the schedule, a new project, update,
the log, the services). In Terminal, inside the code folder, `make help`
lists every command; docs/MANUAL.md, "The commands", says what each does.

Starting from a local folder rather than a clone? `git init` first, because the
secret guard installs itself into git and cannot run without it:

```bash
git init && make hooks && git add -A && git commit -m "chore: initial commit"
```

---

## How it works

| Stage | Module | Notes |
|---|---|---|
| Fetch new recordings | `nextcloud.py` | rclone over WebDAV to DKFZ Nextcloud |
| Announce the work | `pipeline.py` | lock note in `Processing/<ID>/`; the recording itself is never moved |
| Detect the language | `language_id.py`, `lid_runner.py` | VoxLingua107 and Whisper must agree; chooses the engine (`engines.py`) |
| Transcribe, align, diarize | `transcribe.py`, `mlx_runner.py`, `omni_runner.py`, `whisperx_runner.py` | in stages with checkpoints, on-device; Whisper on the Apple GPU (float16), Omnilingual for Georgian (bfloat16), WhisperX on the CPU (float32) as fallback; diarization on the Apple GPU |
| Export for reviewers | `docx_export.py` | DOCX with a provenance header |
| Record how long | `bench.py` | one JSONL row per file; thesis data |
| Upload results | `nextcloud.py` | `rclone copy`, never `sync`; kept locally if refused |
| Mark complete | `state.py` | sentinel written last, after upload succeeds |
| Translate reviewed files | `translate.py` | `_CORRECTED` files only, through the service chosen at setup (DKFZ API, Blablador or Ollama; models in config/services.yaml); every line keeps its timestamp and is checked; one row per file in `state/translation.jsonl` |

Correction and de-identification are done by reviewers; AI-assisted coding is
done in QualCoder. See `docs/QUALCODER.md`.

---

## Data protection in one paragraph

Audio never leaves the machine and there is no cloud ASR. The pipeline's only
outbound calls are to DKFZ Nextcloud (none when the projects are in a folder on
the Mac), model downloads from Hugging Face, which carry no data, and, for
translation and AI coding only, reviewed and de-identified transcripts to
the service chosen at setup (DKFZ's own API, or Helmholtz Blablador; none
with a model on the Mac). De-identification is a human step:
reviewers replace direct identifiers with study codes during correction, which
is what the study protocol specifies. Transcript text does later reach
Forschungszentrum Juelich, but via QualCoder rather than via this pipeline. The
repository contains no participant data and no secrets by design, enforced by
`.gitignore` plus two pre-commit hooks. Full detail in
`docs/DATA-PROTECTION.md`.

---

## Updating

A GitHub copy: `make update` pulls the latest code and rebuilds the Python
environment only when the pinned versions changed. `make rollback
TAG=v0.1.0` goes back to a release; `make update` returns to the latest. A
zip copy is updated with a new zip (docs/INSTALL.md, Part D).

---

## Reproducing a specific result

Tag before any run that produces thesis data. The tag's commit, the full
dependency lock and the Mac are recorded in `docs/REPRODUCIBILITY.md`; that is
what the thesis cites.

---

## Documentation

- `docs/INSTALL.md` - installing, step by step, with or without Nextcloud
- `docs/MANUAL.md` - using it: the workflow, with diagrams, and the commands
- `docs/PROJECTS.md` - the project folder layout
- `docs/ANALYSIS.md` - the AI coding pass and how its model is chosen
- `docs/MAINTENANCE.md` - for the maintainer: what to change when a service or a pin changes, where things live, scheduled runs, several Macs
- `docs/DATA-PROTECTION.md` - how interview data stays in-house
- `docs/REPRODUCIBILITY.md` - pinning, release register, benchmark schema
- `docs/QUALCODER.md` - the coding step and Blablador

Comments in the code refer to the project's internal decision notes
(CLAUDE.md), which are not part of this public copy.

---

## License

MIT. See `LICENSE`.

Model weights carry their own licenses. Whisper is MIT. pyannote's
speaker-diarization-community-1 (pyannoteAI, Herve Bredin and contributors,
https://huggingface.co/pyannote/speaker-diarization-community-1) is
CC-BY-4.0; it is included unmodified in `model-pack/`, with its credit in
`model-pack/speaker-diarization-community-1/NOTICE.txt` and the checksum of
every file in `PACK.json`, so no Hugging Face account is needed. The
other models (Omnilingual ASR, the VoxLingua107 language identification,
the wav2vec2 alignment models, and any language model in Ollama) are
downloaded at first use under their own licenses; none is included here.

The install's speech test uses two public-domain LibriVox readings
(`speech-test/`, credited in its NOTICE.txt).

# Reproducibility

The thesis measures precision, quality and efficiency of this pipeline against
manual analysis. That makes reproducibility a functional requirement: a result
that cannot be traced to an exact software state is not a measurement.

---

## What has to be pinned, and where

| Layer | Pinned by | Recorded in every bench row |
|---|---|---|
| Pipeline code | git tag (`git tag v0.x.y`); a zip copy's `VERSION` file | `git_sha` (`-dirty` if changed and not committed), `git_tag` |
| Pipeline environment (`venv`: WhisperX, pyannote, torch) | `requirements/pipeline.in` (direct), `requirements/pipeline.lock.txt` (full lock, macOS arm64); Python 3.11 minor version | `versions`, incl. `python` |
| Language ID (`venv-lid`: SpeechBrain; Whisper through mlx-whisper on the Apple GPU, faster-whisper on the CPU elsewhere) | `requirements/lid.lock.txt`; Python 3.12 minor version | `language_id.versions`, incl. `python` |
| Whisper on the GPU (`venv-whispermlx`) | `requirements/whispermlx.lock.txt`; Python 3.12 | `versions` (`whispermlx ...`, `whispermlx python`) |
| Omnilingual (`venv-omnilingual`: fairseq2) | `requirements/omnilingual.lock.txt`; Python 3.12 | `versions` (`omnilingual-asr`, `omnilingual python`, ...) |
| rclone | `RCLONE_PIN`, checksum-verified (`scripts/native.sh`) | (pinned) |
| ffmpeg, libsndfile, uv | Homebrew's current versions: not pinned | `tools` |
| Model weights | downloaded on first use from their default branch: not pinned | `models_on_disk` (Hugging Face snapshot commit; file name and size otherwise) |
| Engine, model, precision, decoding, chunk size | `config/config.yaml`, route table | `engine`, `engine_model`, `precision`, `decoding`, `chunk_size` |

Each environment is rebuilt from scratch whenever its lock changes, and
`make run` refuses to start on one built from older pins, so the tag and the
locks say what ran. What the locks cannot fix (the Python patch release uv
installs, Homebrew's tools, the model weights) is recorded in every row
instead, so a transcript can still be attributed exactly; `make doctor`
shows the same versions. Pinning the Python patch releases is possible once
the versions in use are known (from `make doctor`); it would rebuild every
environment once.

The Mac has no sealed image: it runs natively, and an image cannot run on
a Mac's GPU. The Linux VM runs a pinned Docker image (docs/VM.md).

---

## Release register

Record every release that produced thesis data. The commit, not the tag, is
the identifier: tags can be moved, commits cannot.

| Tag | Date | Commit | Mac (chip, memory) | macOS | Engines (precision) | Notes |
|---|---|---|---|---|---|---|
| v0.1.0 | TBD | TBD | TBD | TBD | whispermlx large-v3 (float16); Omnilingual CTC 1B v2 (bfloat16) for ka; WhisperX large-v3 (float32) as fallback | first validated run |
| v0.9.0 | 2026-12-03 | 770ec61 | TBD | TBD | as v0.1.0 | first public release: https://github.com/jimdaza/audio-to-insight (the same code, plus one README sentence), Zenodo 10.5281/zenodo.24796084 (all versions: 10.5281/zenodo.24795616) |
| v0.9.1 | 2026-12-04 | b4d659c | TBD | TBD | as v0.1.0 | public release: plain MIT LICENSE with a NOTICE file, the DOI in CITATION.cff, the public-copy tests skip in the public repository; Zenodo 10.5281/zenodo.24802847 |
| v0.9.2 | 2026-12-04 | b4d659c | - | - | - | published in the public repository only, on the same commit as v0.9.1 (no tag here); the same code as v0.9.1. Zenodo 10.5281/zenodo.24803281 |

```bash
git tag v0.1.0 && git push origin v0.1.0
git rev-parse v0.1.0          # the commit for the register
```

Cite the tag and commit in the thesis methods section:

> Transcription was performed with audio-to-insight v0.1.0 (commit `abc1234`)
> on an Apple Silicon Mac (macOS). The language of each recording was
> identified with VoxLingua107 and Whisper large-v3 (both had to agree).
> Recordings were transcribed with Whisper large-v3 on the Apple GPU
> (whispermlx, float16, greedy decoding), Georgian with Meta's Omnilingual
> ASR CTC 1B v2 (bfloat16); words were aligned with wav2vec2 models and
> speakers separated with pyannote.audio (speaker-diarization-community-1).
> [Name any recording transcribed by the CPU fallback, WhisperX float32 beam
> 5: `engine_fallback` in the bench rows.]

---

## Benchmark data

`bench.py` writes one JSONL row per processed file to
`~/audio-to-insight/system/state/bench.jsonl`:

```json
{
  "ts": "2026-10-02T14:22:11+00:00",
  "project": "Pilot Test",
  "source_file": "ID1/REC001.m4a",
  "audio_seconds": 3612.4,
  "wall_seconds": 5480.2,
  "real_time_factor": 1.517,
  "stage_seconds": {"decode": 9.8, "language_id": 41.2, "transcription": 900.1,
                    "alignment": 820.0, "diarization": 560.1},
  "model": "large-v3",
  "compute_type": "float16",
  "language": "de",
  "diarized": true,
  "aligned": true,
  "n_speakers": 2,
  "n_segments": 412,
  "fallback_reason": null,
  "peak_rss_mb": 11873.4,
  "versions": {"whisperx": "3.8.6", "pyannote.audio": "4.0.7", "torch": "2.8.0",
               "python": "3.11.13", "whispermlx": "3.14.0", "whispermlx python": "3.12.11"},
  "diarize_device": "mps",
  "chunk_size": 30,
  "cut_off_segments": 0,
  "engine": "whispermlx",
  "engine_model": "large-v3",
  "precision": "float16",
  "decoding": "greedy",
  "engine_device": "mps",
  "engine_planned": "whispermlx",
  "word_timing": "wav2vec2",
  "engine_fallback": null,
  "engine_peak_rss_mb": 950.2,
  "gpu_peak_mb": 3480.0,
  "language_id": {"verdict": "de", "voxlingua107": {"language": "de", "votes": "5/5"},
                  "whisper": {"language": "de", "votes": "5/5"}, "seconds": 41.2, "error": null,
                  "versions": {"speechbrain": "1.0.3", "python": "3.12.11"}},
  "runtime": "native-macos",
  "host": "mac-one",
  "tools": {"python": "3.11.13", "ffmpeg": "8.0", "uv": "0.9.2", "libsndfile": "1.2.2_1"},
  "models_on_disk": {"mlx-community/whisper-large-v3-mlx": "1a2b3c4d5e6f",
                     "pyannote/speaker-diarization-community-1": "3533c8cf8e36",
                     "omniASR-CTC-1B-v2.pt": "3712345678 bytes"},
  "git_sha": "abc1234",
  "git_tag": "v0.1.0"
}
```

`wall_seconds` covers download, transcription and DOCX, not the upload (a
refused upload is retried later and must not distort timings).
`stage_seconds` comes from the staged runner; `peak_rss_mb` is the peak memory
of the whisperx process; `versions` names exactly what produced the
transcript. `make bench` summarises per `runtime` (`native-macos`; rows from
the retired Docker setup say `docker`) and never pools them. `git_tag` is the
release tag (null when the code is not a tagged release: then it is not
thesis data). `cpu_threads_used` is the thread count when one was set
(null: the library's default). Rows written before 2026-10-26 also carry
`sealed_image` (always false here), a leftover of the retired Docker image. `tools` and
`models_on_disk` record what the lock files cannot pin (see the table above);
`models_on_disk` lists every model downloaded on this Mac, a superset of what
one file used. After each file the log
shows the same row as one `Timing:` line. `diarize_device` is where
diarization actually ran: "mps" (Apple GPU, the default) or "cpu" (set in
config.yaml, or the fallback when the GPU failed). `chunk_size` is the
seconds of audio per Whisper chunk; `cut_off_segments` counts the chunks
whose text Whisper's 448-token limit cut off (text missing). A row with cut-
off segments measures an incomplete transcript: report it, or redo the file
with shorter chunks, before using it for WER.

`engine` to `word_timing` say what transcribed the file
(engines.py): the engine (whispermlx, omnilingual or whisperx), its model,
precision and decoding (greedy, greedy (CTC), beam 5), the device it
ran on, `engine_planned` (what the route table chose, or the forced engine),
how word times were found, and `engine_fallback` (why another engine stepped
in for the planned one, else null). `engine_peak_rss_mb` and `gpu_peak_mb` are the
GPU engine's process memory and MLX's own GPU peak (RSS misses GPU memory
on a Mac). `compute_type` is the precision actually used (float16 for
whispermlx). `language_id` holds both detectors' answers and
the verdict (UNCERTAIN when they disagree, with `error` when it could not
run, `NOT CHECKED` on a forced Whisper run, which skips it); its time is
`stage_seconds.language_id` and is part of `wall_seconds`.
`stage_seconds.decode` is the one decoding of the recording to 16 kHz
(since 2026-10-16; earlier rows carry that time inside language ID and
transcription). Rows written before these fields existed are WhisperX,
float32, beam 5, without language ID. `make bench` reports each setup
(runtime / engine / model / precision / decoding / with language ID /
decoded once / after a GPU fallback / diarization device) separately and
never pools them.

Real-time factor is wall clock divided by audio duration: 1.5 means a one-hour
interview takes ninety minutes. This is the efficiency measure the thesis
reports, and it is only interpretable alongside the hardware and compute type,
which is why both are in every row.

---

## Determinism, honestly

An identical code version and lock do **not** guarantee identical
transcripts.

- Whisper on the GPU decodes greedily with temperature fallback (whispermlx);
  the CPU fallback uses beam search (5). Temperature fallback samples when
  greedy output fails its checks, and GPU and CPU thread scheduling can
  reorder floating-point accumulation, so a rerun can differ slightly.
- Omnilingual (CTC, greedy) has no sampling, but bfloat16 on the GPU is not
  guaranteed bit-identical across macOS or library versions.
- pyannote diarization is seeded, but speaker label assignment
  (`SPEAKER_00` vs `SPEAKER_01`) is not stable across runs. Compare diarization
  by cluster membership, never by label.
- Different CPU microarchitectures produce slightly different numerics.

What you can promise: the same code, lock, config and input will produce transcripts
that agree to within a small and reportable word error rate. Measure it once,
report it, and do not claim bit-identity.

Record the hardware alongside results. Two Macs with different core counts are
two different experimental conditions.

---

## Experimental variables to fix before the validation run

Decide these once, write them down, do not change them mid-study:

- `model` (large-v3) and `whisper_engine` (whispermlx)
- `whisper_precision` (float16) and `omnilingual_precision` (bfloat16): the
  owner's decisions; `compute_type` (float32) for the WhisperX fallback
- `omnilingual_model` (omniASR_CTC_1B_v2) and the route table `engines`
  (which languages go to Omnilingual)
- `chunk_size` (30), `batch_size`
- whether diarization is on, and `diarize_device`

Any change to these means a new tag and a new row in the release register.

---

## Reproducing a published result

On an Apple Silicon Mac:

```bash
gh repo clone jimdaza/audio-to-insight-Mac     # private: docs/INSTALL.md, Part E
cd audio-to-insight-Mac
git checkout v0.1.0
bash install.sh
```

(Or from the public clean copy, once released; see Archiving.) `bash
install.sh` builds every environment from that tag's locks. Model weights are
not redistributed, so the first run downloads them from their default
branch: compare `models_on_disk` in the new rows with the original ones; a
different snapshot means the weights changed upstream.

---

## Archiving

At submission (owner's decision, 2026-10-09: this repository stays private;
its history names a study and holds internal notes):

1. Tag the final release here.
2. Make the public release as a clean copy: a new repository whose first
   commit is the code at that tag (`make bundle` makes exactly that set of
   files).
3. Enable the Zenodo integration on the public repository and create a
   GitHub release there; Zenodo mints a DOI.
4. Record the DOI, and the private tag and commit it came from, in
   `CITATION.cff` and in the thesis.

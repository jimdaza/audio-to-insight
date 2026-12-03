# Speech-engine try-out (Mac, outside the pipeline)

Which engine transcribes a language best on our own interviews? Owner's test,
2026-10-09: Georgian (Whisper large-v3 drops most of the text) and Arabic
(Whisper is weak on dialects). Nothing here is part of a pipeline run.

| Engine | Model | For | License, access |
|---|---|---|---|
| `fastconformer` | nvidia/stt_ka_fastconformer_hybrid_large_pc | Georgian | CC-BY-4.0, open |
| `omnilingual` | omniASR_CTC_1B_v2 (Meta, 3.7 GB; `TRIAL_MODEL=omniASR_CTC_300M_v2` for the 1.3 GB one) | any, incl. Georgian and Arabic | Apache-2.0, open; `brew install libsndfile` |
| `whisperx` | large-v3, the pipeline's own environment and models | the baseline, run as the pipeline runs it (CPU) | already installed |
| `whispermlx` | large-v3 (mlx-community/whisper-large-v3-mlx, 3 GB), float32 | the same Whisper on the Apple GPU | BSD-2 (whispermlx), MIT (mlx-whisper, Whisper) |
| `cohere` | CohereLabs/cohere-transcribe-arabic-07-2026 | Arabic and its dialects | Apache-2.0; accept its terms once on Hugging Face |

## Run

On a local copy of the recording (the original stays in Nextcloud):

```bash
make asr-trial ENGINE=fastconformer AUDIO="$HOME/Desktop/ID12.m4a" LANGUAGE=ka TO=13:57
make asr-trial ENGINE=omnilingual   AUDIO="$HOME/Desktop/ID12.m4a" LANGUAGE=ka TO=13:57
make score REF="ID12_transcript_CORRECTED.docx" LANGUAGE=ka TO=13:57 \
  HYP="ID12_transcript.docx" \
  HYP2="$HOME/audio-to-insight/system/experiments/results/ID12.fastconformer.txt" \
  HYP3="$HOME/audio-to-insight/system/experiments/results/ID12.omnilingual.txt"
```

A folder works too (`AUDIO="$HOME/Desktop/copies"`): every audio file in
it, one after another; a file that fails does not stop the rest. Then
`make asr-summary` prints, per file and engine, the time taken, the real-time
factor (time / audio), the speed, the device and peak memory, and a total per
engine. The texts themselves are in `~/audio-to-insight/system/experiments/results/`
(in your home folder, not in the repository): `make asr-results` opens it.

`HYP` can be the pipeline's own DOCX from AI_Backup (Whisper), for the
baseline. `make score` prints CER, WER, deletion rate (missing text),
repeated 5-grams (looping) and script share, and appends the numbers (no
text) to `~/audio-to-insight/system/experiments/scores.csv`.

## What it does

- Each engine gets its own environment in `~/audio-to-insight/system/experiments/`,
  pinned by `ENGINE.lock.txt` here (Apple Silicon, Python 3.12, macOS 15 or
  newer; `make asr-trial-lock` regenerates them). The pipeline's environment
  is never touched.
- The excerpt is cut with ffmpeg to 16 kHz mono, split into pieces of about
  20 s at the quietest moment (the same for every engine), transcribed, and
  deleted. Models are downloaded once into `experiments/cache/`.
- Results (`experiments/results/`) are interview text: participant data.
  Delete `~/audio-to-insight/system/experiments` when the test is over.

## Whisper on the Apple GPU (whispermlx)

whispermlx is a fork of WhisperX that runs Whisper through Apple's MLX: the
same voice detection (pyannote, on the CPU), 30 s chunks and language
detection, with Whisper itself on the GPU. Owner's rule: float32, as the
pipeline. whispermlx ignores `compute_type` and mlx-whisper's float16 switch
only covers the audio, so the trial loads the model itself, casts every
weight to float32 and stops if any is not, then computes in float32. The
published weights are float16, as OpenAI's own and the pipeline's
CTranslate2 model are, so this is float32 computing on the same weights.

Known differences from the pipeline's Whisper, which the comparison
measures rather than assumes away: mlx-whisper decodes greedily (no beam
search; faster-whisper uses 5 beams) and chunks are transcribed one after
another (no batching). The 448-token limit per chunk is Whisper's own, so
Georgian is cut off here too.

```bash
make asr-trial ENGINE=whispermlx AUDIO="$HOME/Desktop/trial_copies" LANGUAGE=auto
make asr-summary
```

What float32 costs: `TRIAL_PRECISION=float16 make asr-trial ENGINE=whispermlx
...` runs the same in float16 (results named `...whispermlx-float16.txt`).
`make asr-summary` then shows both speeds and `make score` whether any word
changes. The pipeline's rule stays float32 unless the owner decides
otherwise.

## Environments shared with the pipeline

`whisperx`, `whispermlx`, `omnilingual` and `lid` run in the pipeline's own
environments (`~/audio-to-insight/system/venv`, `venv-whispermlx`,
`venv-omnilingual`, `venv-lid`, pinned by the `requirements-*.lock.txt`
files at the repository root and built by `make update`), with the
pipeline's models (`~/audio-to-insight/system/models`). So a try-out runs exactly
what the pipeline runs. The other engines keep their own environments here.

## Language detection (make lid)

Omnilingual's CTC models do not detect the language, but the language decides
the engine, the alignment model and the right-to-left layout. `make lid`
tests two independent detectors on each recording, without transcribing:
SpeechBrain's VoxLingua107 (audio language ID, 107 languages, Apache-2.0,
about 20 MB) and Whisper large-v3's own detection (the pipeline's model,
nothing new to download). Each judges five stretches spread over the
recording (the loudest near each point); the verdict is the language when
both agree with a clear majority, otherwise UNCERTAIN.

Since 2026-10-09 this is the pipeline's own language ID: the code is
`src/audio_to_insight/lid_runner.py` and the environment is the pipeline's
`~/audio-to-insight/system/venv-lid` (`requirements/lid.lock.txt`, built by
`make update`), so `make lid` and a pipeline run judge a recording the same
way.

```bash
make lid AUDIO="$HOME/Desktop/trial_copies"   # a file or a folder
make asr-summary                              # the verdicts, with the speeds
```

## One environment for the pipeline and Omnilingual? (test)

fairseq2 0.6 declares numpy below 2, WhisperX 3.8 needs numpy 2. The cap
looks declarative (no NumPy C-API in fairseq2n, only NumPy-2 APIs in its
Python code), so `combined.lock.txt` holds both with numpy forced to the
pipeline's version. Run both engines in it and compare with their own
environments:

```bash
TRIAL_ENV=combined make asr-trial ENGINE=omnilingual AUDIO="$HOME/Desktop/ID12.WAV" LANGUAGE=ka
TRIAL_ENV=combined make asr-trial ENGINE=whisperx    AUDIO="$HOME/Desktop/ID12.WAV" LANGUAGE=ka
cd ~/audio-to-insight/system/experiments/results
diff ID12.omnilingual-omniASR_CTC_1B_v2.txt ID12.omnilingual-omniASR_CTC_1B_v2-combined.txt && echo same
diff ID12.whisperx.txt ID12.whisperx-combined.txt && echo same
```

Same text from both means one environment is enough for the pipeline.

## File names

`RECORDING.ENGINE[-MODEL][-ENV].txt` and `.json` in
`~/audio-to-insight/system/experiments/results/`. A run with FROM/TO carries its
range (`ID12@0-13m57.omnilingual-...txt`), so it never overwrites the full
recording's result. A recording in a subfolder of a folder run is named
with `__` (`sub__REC1`).

## Device

On a Mac the engines run on the Apple GPU ("mps") first, and on the CPU if
the GPU fails, the same rule as the pipeline's diarization; the result's
.json records the device used and any fallback. `TRIAL_DEVICE=cpu` forces
the CPU, to compare.

## Not verified yet (first run will tell)

Installs were resolved for macOS on Apple Silicon, but nothing here has run:
NeMo on a Mac, the Omnilingual pipeline's device handling, and whether
Cohere's model runs on the Apple GPU (it falls back to the CPU with
`TRIAL_DEVICE=cpu`). Expect a fix or two after the first run.

#!/usr/bin/env bash
# Try a speech engine (or language detection) on a local copy, outside the
# pipeline.
#
#   lab/asr_trial.sh ENGINE AUDIO LANG [FROM] [TO]
#   make asr-trial ENGINE=omnilingual AUDIO=~/Desktop/ID12.m4a LANGUAGE=ka TO=13:57
#   make asr-trial ENGINE=omnilingual AUDIO=~/Desktop/copies LANGUAGE=auto  (a folder)
#   make lid AUDIO=~/Desktop/copies                       (language detection only)
#
# ENGINE: whisperx (the pipeline's own, the baseline), whispermlx (the same
# Whisper on the Apple GPU, float32), omnilingual (any language),
# fastconformer (Georgian), cohere (Arabic), lid (VoxLingua107 and
# Whisper language detection, no transcript). FROM and TO cut the excerpt
# (e.g. 0 and 13:57); default: all. AUDIO may be a folder: every audio file
# in it, one after another.
# Options: TRIAL_MODEL= another model of the engine; TRIAL_DEVICE=cpu|mps
# (default: the Apple GPU, CPU as fallback); TRIAL_ENV=combined (the test
# environment holding the pipeline and Omnilingual together);
# TRIAL_PRECISION=float16 (whispermlx only; default float32 here; the
# pipeline itself runs whispermlx in float16, by the owner's decision).
#
# Everything stays on this Mac, in ~/audio-to-insight/system/experiments/:
#   venv-NAME/  each engine's own environment, pinned in
#               lab/asr_trial/NAME.lock.txt (whisperx, whispermlx,
#               omnilingual and lid use the pipeline's own environments, venv
#               and venv-NAME, never rebuilt here)
#   cache/      downloaded models
#   results/    RECORDING.ENGINE.txt (timestamped text), .json (timings),
#               RECORDING.lid.json (language verdicts)
# The 16 kHz excerpt is deleted when the run ends. Nothing is written to
# Nextcloud or to the repository. AUDIO must be a local copy: the original
# in Nextcloud is never touched.
#
# Delete ~/audio-to-insight/system/experiments to remove every trace (results are
# interview text: participant data).
set -euo pipefail

ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
die()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; exit 1; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# No usage reports from any tool or library (docs/EGRESS-AUDIT.md).
# shellcheck source=scripts/privacy_env.sh
. "$REPO/scripts/privacy_env.sh"
# shellcheck source=scripts/paths.sh
. "$REPO/scripts/paths.sh"
EXP="$HOME_DIR/experiments"
TRIAL="$REPO/lab/asr_trial"

[ "$#" -ge 3 ] || die "usage: lab/asr_trial.sh ENGINE AUDIO LANG [FROM] [TO]"
ENGINE="$1"; AUDIO="$2"; LANG_CODE="$3"; FROM="${4:-}"; TO="${5:-}"
case "$ENGINE" in whisperx|whispermlx|fastconformer|omnilingual|cohere|lid) ;; *)
  die "ENGINE must be whisperx, whispermlx, fastconformer, omnilingual, cohere or lid, not '$ENGINE'" ;; esac
[ "$(uname -s)" = "Darwin" ] || die "the try-out environments are locked for an Apple Silicon Mac"

# A folder: every audio file in it (and its subfolders), one after another.
# A file that fails is reported and the rest go on. Results are named after
# the path inside the folder (sub/REC1.m4a -> sub__REC1), so equal file names
# in different subfolders never overwrite each other.
if [ -d "$AUDIO" ]; then
  AUDIO="${AUDIO%/}"
  failed=0; done_n=0
  while IFS= read -r -d '' f; do
    rel="${f#"$AUDIO"/}"; rel="${rel%.*}"
    echo; echo "== $rel"
    if TRIAL_STEM="${rel//\//__}" bash "$0" "$ENGINE" "$f" "$LANG_CODE" "$FROM" "$TO"; then
      done_n=$((done_n + 1))
    else
      failed=$((failed + 1)); echo "  (failed; going on with the next file)"
    fi
  done < <(find "$AUDIO" -type f \( -iname '*.wav' -o -iname '*.mp3' -o -iname '*.m4a' \
    -o -iname '*.ogg' -o -iname '*.opus' -o -iname '*.flac' -o -iname '*.mp4' \
    -o -iname '*.mkv' -o -iname '*.mov' \) ! -name '.*' -print0 | sort -z)
  [ $((done_n + failed)) -gt 0 ] || die "no audio files in $AUDIO"
  echo; echo "  $ENGINE: $done_n done, $failed failed. Table: make asr-summary"
  echo "  Results: $EXP/results  (open them: make asr-results)"
  [ "$failed" -eq 0 ]; exit
fi
[ -f "$AUDIO" ] || die "audio file or folder not found: $AUDIO"
command -v uv >/dev/null 2>&1 || die "uv missing: brew install uv"
command -v ffmpeg >/dev/null 2>&1 || die "ffmpeg missing: brew install ffmpeg"
LOCK="$TRIAL/$ENGINE.lock.txt"
PYVER=3.12
# TRIAL_ENV=combined: run the engine in the test environment that holds the
# pipeline and Omnilingual together (lab/asr_trial/combined.in).
if [ -n "${TRIAL_ENV:-}" ]; then
  LOCK="$TRIAL/$TRIAL_ENV.lock.txt"; PYVER=3.11
  [ -f "$LOCK" ] || die "no such test environment: $TRIAL_ENV"
fi

# Seconds from "837", "13:57" or "0:13:57".
seconds() {
  echo "$1" | awk -F: '{ s = 0; for (i = 1; i <= NF; i++) s = s * 60 + $i; print s }'
}

# -- the engine's environment, rebuilt when its lock changes ------------------
# whisperx is the pipeline's own environment and models: the baseline, run
# exactly as installed (bash install.sh, make update), never rebuilt here.
if [ -n "${TRIAL_ENV:-}" ]; then
  VENV="$EXP/venv-$TRIAL_ENV"
elif [ "$ENGINE" = whisperx ]; then
  VENV="$HOME_DIR/venv"
  [ -x "$VENV/bin/python" ] || die "the pipeline is not installed here: bash install.sh"
elif [ "$ENGINE" = lid ] || [ "$ENGINE" = whispermlx ] || [ "$ENGINE" = omnilingual ]; then
  # The pipeline's own environments (requirements/lid.lock.txt,
  # requirements/whispermlx.lock.txt, requirements/omnilingual.lock.txt),
  # built by make update.
  VENV="$HOME_DIR/venv-$ENGINE"
  [ -x "$VENV/bin/python" ] || die "the $ENGINE environment is missing: make update"
else
  VENV="$EXP/venv-$ENGINE"
fi
mkdir -p "$EXP"
want=""
case "$VENV" in "$HOME_DIR/venv"|"$HOME_DIR/venv-"*) ;; *)
  want="$(shasum -a 256 "$LOCK" | cut -c1-16)" ;; esac
if [ -n "$want" ] && [ "$(cat "$VENV/.lock-id" 2>/dev/null)" != "$want" ]; then
  echo "  Setting up $ENGINE's environment (first time: several minutes)..."
  rm -rf "$VENV"
  uv venv -q --python "$PYVER" "$VENV" || die "could not create $VENV"
  uv pip install -q --python "$VENV/bin/python" -r "$LOCK" || die "install failed for $ENGINE"
  echo "$want" > "$VENV/.lock-id"
fi
ok "$ENGINE environment ready"

if [ "$ENGINE" = omnilingual ] && ! { [ -e /opt/homebrew/lib/libsndfile.dylib ] \
  || [ -e /usr/local/lib/libsndfile.dylib ]; }; then
  die "Omnilingual needs libsndfile: brew install libsndfile"
fi

# Cohere's model is gated: accept its terms once on Hugging Face (same account
# as the pipeline's token), then the token from .env is used to download it.
if [ "$ENGINE" = cohere ]; then
  token="$(sed -n 's/^HF_TOKEN=//p' "$REPO/.env" 2>/dev/null | tail -1 | tr -d '"'"'")"
  [ -n "$token" ] || die "no HF_TOKEN in .env (make setup)"
  export HF_TOKEN="$token"
fi

# -- the excerpt: a 16 kHz mono copy, deleted at the end ------------------------
mkdir -p "$EXP/work" "$EXP/results" "$EXP/cache"
WORK="$(mktemp -d "$EXP/work/trial.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
cut=()
offset=0
if [ -n "$FROM" ]; then offset="$(seconds "$FROM")"; cut+=(-ss "$offset"); fi
if [ -n "$TO" ]; then cut+=(-t "$(awk -v a="$offset" -v b="$(seconds "$TO")" 'BEGIN { print b - a }')"); fi
ffmpeg -nostdin -loglevel error -i "$AUDIO" ${cut[@]+"${cut[@]}"} \
  -ar 16000 -ac 1 -c:a pcm_s16le "$WORK/excerpt.wav" || die "ffmpeg could not read $AUDIO"
ok "excerpt ready (from ${FROM:-start} to ${TO:-end})"

if [ -n "${TRIAL_STEM:-}" ]; then stem="$TRIAL_STEM"; else stem="$(basename "$AUDIO")"; stem="${stem%.*}"; fi
# An excerpt gets its range in the name (ID12@0-13m57), so it never
# overwrites the full recording's result, or another excerpt's.
if [ -n "$FROM$TO" ]; then stem="$stem@${FROM:-0}-${TO:-end}"; stem="${stem//:/m}"; fi
export HF_HOME="$EXP/cache/huggingface" XDG_CACHE_HOME="$EXP/cache" TORCH_HOME="$EXP/cache/torch"
if [ "$ENGINE" = whisperx ] || [ "$ENGINE" = whispermlx ]; then
  # The pipeline's own downloaded models, so nothing is downloaded twice.
  export HF_HOME="$HOME_DIR/models/huggingface" TORCH_HOME="$HOME_DIR/models/torch"
fi
# Omnilingual's model: the pipeline's own copy (models/fairseq2), so the
# try-out and a pipeline run use one download.
export FAIRSEQ2_CACHE_DIR="$HOME_DIR/models/fairseq2"
export PYTORCH_ENABLE_MPS_FALLBACK=1
# A Conda shell ("(base)") makes fairseq2 look for libsndfile only inside
# Conda and miss Homebrew's. The engines run in their own environment, so
# Conda's variables are dropped for them.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PROMPT_MODIFIER \
  CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
if [ "$ENGINE" = lid ]; then
  # Language identification only: no transcript is written.
  export HF_HOME="$HOME_DIR/models/huggingface"  # the pipeline's Whisper model
  "$VENV/bin/python" -I "$TRIAL/lid.py" "$WORK/excerpt.wav" "$EXP/results" --stem "$stem"
  exit
fi
"$VENV/bin/python" -I "$TRIAL/trial.py" "$ENGINE" "$WORK/excerpt.wav" "$EXP/results" \
  --language "$LANG_CODE" --offset "$offset" --stem "$stem" \
  ${TRIAL_MODEL:+--model "$TRIAL_MODEL"} ${TRIAL_DEVICE:+--device "$TRIAL_DEVICE"} \
  ${TRIAL_ENV:+--tag "$TRIAL_ENV"} ${TRIAL_PRECISION:+--precision "$TRIAL_PRECISION"}

echo
echo "  Score it against the corrected transcript, same range:"
echo "    make score REF=\"<corrected .docx>\" HYP=\"$(ls -t "$EXP/results/$stem.$ENGINE"*.txt | head -1)\" LANGUAGE=$LANG_CODE${FROM:+ FROM=$FROM}${TO:+ TO=$TO}"

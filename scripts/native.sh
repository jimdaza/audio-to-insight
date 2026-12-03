#!/usr/bin/env bash
# =============================================================================
#  The pipeline on a Mac: run directly on macOS, in a pinned Python
#  environment ("native mode"). This repository is Mac-only (Apple Silicon).
#
#  Why not Docker: in a Linux VM on a Mac, whisperx cannot use Apple's
#  Accelerate framework, which CTranslate2 uses natively on Apple Silicon;
#  for float32 that made Docker several times slower. The pins also have no
#  linux/arm64 build (torchcodec).
#
#  Everything the pipeline installs, downloads or produces lives in
#  ~/audio-to-insight/system (scripts/paths.sh; AUDIO_TO_INSIGHT_HOME
#  overrides), beside this program in ~/audio-to-insight/app, which holds
#  only code and configuration:
#
#    python/   the Python 3.11 interpreter (uv-managed)
#    venv/     the pinned packages (requirements/pipeline.in + requirements/pipeline.lock.txt)
#    venv-lid/ language ID before transcription (requirements/lid.lock.txt)
#    venv-whispermlx/  Whisper on the Apple GPU (requirements/whispermlx.lock.txt)
#    venv-omnilingual/ Omnilingual ASR (requirements/omnilingual.lock.txt)
#    bin/      rclone, pinned (RCLONE_PIN below), checksum-verified
#    models/   Whisper, alignment and pyannote weights
#    cache/    download caches (uv, matplotlib, ...)
#    staging/  logs/  state/   the pipeline's working data
#
#  Paths come from $HOME, so the same commands work for any user on any Mac.
#  Every benchmark row records runtime=native-macos, so timings never mix
#  with rows from the retired Docker setup. Outside the folder: Homebrew's uv
#  and ffmpeg.
#
#  Normally used through make:
#    bash install.sh (setup), make update, make dry-run, make run, make bench,
#    make logs, make wer, make score, make new-project, make forget-project.
#  Directly:
#    scripts/native.sh setup        once: tools, Python environment, rclone
#    scripts/native.sh dry-run      read only: what would be processed
#    scripts/native.sh run [-v]     process what is waiting
#    scripts/native.sh bench        benchmark summary (thesis data)
#    scripts/native.sh logs         follow the pipeline log
#    scripts/native.sh wer          word error rate vs corrected transcripts
#    scripts/native.sh forget-project NAME [--drop-bench] [--confirm]
# =============================================================================
set -uo pipefail

ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }
die()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; exit 1; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
# No usage reports from any tool or library (docs/EGRESS-AUDIT.md).
# shellcheck source=scripts/privacy_env.sh
. "$REPO/scripts/privacy_env.sh"

[ "$(uname -s)" = "Darwin" ] || die "audio-to-insight runs on macOS only (Apple Silicon)"
[ "$(uname -m)" = "arm64" ] \
  || die "this Mac has an Intel processor: audio-to-insight needs Apple Silicon (M1 or later)"

# Homebrew's tools (ffmpeg, uv) even in a Terminal whose profile lacks
# Homebrew's path lines.
for _brew in /opt/homebrew/bin/brew /usr/local/bin/brew; do
  if [ -x "$_brew" ] && ! command -v brew >/dev/null 2>&1; then
    eval "$("$_brew" shellenv)"
  fi
done

# shellcheck source=scripts/paths.sh
. "$REPO/scripts/paths.sh"
# shellcheck source=scripts/runtime_env.sh
. "$REPO/scripts/runtime_env.sh"
VENV="$HOME_DIR/venv"
BIN="$HOME_DIR/bin"
MODELS="$HOME_DIR/models"
CACHE="$HOME_DIR/cache"

# Code and data stay apart: the repository must not be the native folder or
# inside it (a clone made straight into the home folder would be), nor the
# other way round.
case "$REPO/" in
  "$HOME_DIR/"*)
    echo "  The code ($REPO) sits where the pipeline keeps its own files ($HOME_DIR)."
    echo "  Move the code once, then run the installer again from its new place:"
    echo "    mv \"$REPO\" \"$A2I_APP\" && cd \"$A2I_APP\" && bash install.sh"
    die "code and pipeline files must be in different folders" ;;
esac
case "$HOME_DIR/" in
  "$REPO/"*) die "the pipeline folder $HOME_DIR is inside the program ($REPO). Set AUDIO_TO_INSIGHT_HOME to a folder outside it." ;;
esac

# A download refused or cut off: most often the network. DKFZ's Dienst
# network blocks some of the downloads (owner, 2026-10-28: Python's own
# download failed there and worked on another network).
download_failed() {
  echo "  A download failed (see the message above). If this Mac is on a network"
  echo "  that blocks downloads (at DKFZ: Dienst), connect to another network"
  echo "  (eduroam, a guest network, home), then run the same command again;"
  echo "  everything already done is kept. Afterwards the Mac can go back."
  die "$1"
}

# uv keeps its interpreter and download cache in the folder too.
export UV_PYTHON_INSTALL_DIR="$HOME_DIR/python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_CACHE_DIR="$CACHE/uv"

case "$(uname -m)" in
  arm64) RCLONE_ARCH=arm64 ;;
  *) RCLONE_ARCH=amd64
     warn "this is an Intel Mac: native mode works, but without Apple Silicon's speed-up" ;;
esac
# The pinned rclone version (scripts/doctor.sh reads it from this line).
# Not RCLONE_VERSION: rclone reads every RCLONE_* environment variable as a
# flag. Changing it: check the release's SHA256SUMS and run make update.
RCLONE_PIN=1.68.2

lock_id() { lock_hash requirements/pipeline.in requirements/pipeline.lock.txt; }
side_lock_id() { lock_hash "requirements/$1.lock.txt"; }

# The pipeline's side environments, kept out of its own venv and run as
# subprocesses: venv-lid (language ID: SpeechBrain VoxLingua107 +
# faster-whisper, lid_runner.py), venv-whispermlx (Whisper on the Apple
# GPU, mlx_runner.py) and venv-omnilingual (Omnilingual ASR, omni_runner.py). Each is rebuilt from scratch whenever its lock
# changes. Python 3.12, as the owner's try-out that tested them.
install_side() {
  local name="$1" what="$2" venv="$HOME_DIR/venv-$1"
  if [ -d "$venv" ] && [ "$(cat "$venv/.lock-id" 2>/dev/null)" != "$(side_lock_id "$name")" ]; then
    echo "  The $what pins changed: rebuilding $venv"
    rm -rf "$venv"
  fi
  if [ ! -x "$venv/bin/python" ]; then
    echo "  Installing the $what environment (first time: a few minutes)..."
    uv venv -q --python 3.12 "$venv" || download_failed "could not create $venv"
  fi
  uv pip install -q --python "$venv/bin/python" -r "requirements/$name.lock.txt" \
    || download_failed "$what package install failed"
  side_lock_id "$name" > "$venv/.lock-id"
  ok "$what environment ready: $("$venv/bin/python" --version)"
}

install_rclone() {
  if [ -x "$BIN/rclone" ] && "$BIN/rclone" version 2>/dev/null | head -1 | grep -q "v$RCLONE_PIN\$"; then
    ok "rclone $RCLONE_PIN present"
    return
  fi
  echo "  Installing rclone $RCLONE_PIN into $BIN..."
  local name="rclone-v$RCLONE_PIN-osx-$RCLONE_ARCH"
  local tmp
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/$name.zip" "https://downloads.rclone.org/v$RCLONE_PIN/$name.zip" \
    || download_failed "rclone download failed"
  curl -fsSL -o "$tmp/SHA256SUMS" "https://downloads.rclone.org/v$RCLONE_PIN/SHA256SUMS" \
    || download_failed "rclone checksum download failed"
  local want got
  want="$(grep " $name.zip\$" "$tmp/SHA256SUMS" | awk '{print $1}')"
  got="$(shasum -a 256 "$tmp/$name.zip" | awk '{print $1}')"
  [ -n "$want" ] && [ "$want" = "$got" ] || die "rclone checksum does not match"
  unzip -q "$tmp/$name.zip" -d "$tmp" || die "could not unpack rclone"
  install -m 0755 "$tmp/$name/rclone" "$BIN/rclone"
  xattr -d com.apple.quarantine "$BIN/rclone" 2>/dev/null || true
  rm -rf "$tmp"
  "$BIN/rclone" version | head -1 | grep -q "v$RCLONE_PIN\$" || die "rclone does not start"
  ok "rclone $RCLONE_PIN installed"
}

setup() {
  command -v brew >/dev/null 2>&1 || die "Homebrew is missing: run  bash install.sh  (it installs it)"
  for tool in uv ffmpeg; do
    if command -v "$tool" >/dev/null 2>&1; then
      ok "$tool present"
    else
      echo "  Installing $tool with Homebrew..."
      [ -w "$(brew --prefix)" ] || die "Homebrew belongs to another account on this Mac (no write permission): ask that person to run  brew install $tool  once"
      brew install -q "$tool" || die "brew install $tool failed"
    fi
  done
  # Omnilingual (fairseq2) reads audio through libsndfile, a library, not a
  # command, so it is checked with Homebrew itself.
  if brew list --versions libsndfile >/dev/null 2>&1; then
    ok "libsndfile present"
  else
    echo "  Installing libsndfile with Homebrew (Omnilingual needs it)..."
    [ -w "$(brew --prefix)" ] || die "Homebrew belongs to another account on this Mac (no write permission): ask that person to run  brew install libsndfile  once"
    brew install -q libsndfile || die "brew install libsndfile failed"
  fi
  # Once, on a Mac set up before the tidy layout: its files into system/.
  bash "$REPO/scripts/tidy_layout.sh" || die "tidying the folder stopped (see above)"
  mkdir -p "$HOME_DIR" "$BIN" "$MODELS" "$CACHE" \
    "$HOME_DIR/staging" "$HOME_DIR/logs" "$HOME_DIR/state" || die "could not create $HOME_DIR"
  ok "pipeline folder: $HOME_DIR"
  if [ "$HOME_DIR" = "$A2I_TOP/system" ]; then
    printf '%s' "$A2I_README_TEXT" > "$A2I_TOP/README.txt" \
      || warn "could not write $A2I_TOP/README.txt"
    # Double-clicked in Finder, it opens Terminal with the menu.
    starter="$A2I_TOP/audio-to-insight.command"
    { echo '#!/bin/bash'
      echo '# Opens the audio-to-insight menu. Made by make setup; safe to delete.'
      printf 'cd %q && exec make menu\n' "$REPO"
    } > "$starter" && chmod 755 "$starter" \
      || warn "could not write $starter"
  fi
  install_rclone

  # Rebuilt from scratch whenever the pins change, so no package from an
  # older set lingers in it.
  if [ -d "$VENV" ] && [ "$(cat "$VENV/.lock-id" 2>/dev/null)" != "$(lock_id)" ]; then
    echo "  The pinned versions changed: rebuilding $VENV"
    rm -rf "$VENV"
  fi
  if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.11 "$VENV" || download_failed "could not create $VENV"
  fi
  echo "  Checking the pinned packages (the first install takes several minutes)..."
  uv pip install --python "$VENV/bin/python" -r requirements/pipeline.in -c requirements/pipeline.lock.txt \
    || download_failed "package install failed"
  lock_id > "$VENV/.lock-id"
  if ! check_output=$("$VENV/bin/whisperx" --help 2>&1); then
    echo "$check_output" | tail -25
    die "whisperx is installed but does not start (error above)"
  fi
  ok "Python environment ready: $("$VENV/bin/python" --version)"
  install_side lid "language ID"
  install_side whispermlx "GPU Whisper (whispermlx)"
  install_side omnilingual "Omnilingual"
  install_pack
  # The analysis code's own environment is retired (owner, 2026-10-31): it runs
  # in venv/ now. Only a Python environment is removed (it has pyvenv.cfg).
  if [ -f "$HOME_DIR/venv-analysis/pyvenv.cfg" ]; then
    rm -rf "$HOME_DIR/venv-analysis" && ok "old venv-analysis removed (the analysis code runs in venv/)"
  fi
  [ -f .env ] || warn ".env missing: type 'make setup' for the credentials"
  [ -f config/config.yaml ] || warn "config/config.yaml missing: cp config/config.example.yaml config/config.yaml"
  echo
  echo "  Models are downloaded into $MODELS when first needed (English and"
  echo "  German by the install's speech test): Whisper once, for the GPU"
  echo "  (mlx-community/whisper-large-v3-mlx, about 3 GB), which transcription"
  echo "  and the language check share; VoxLingua107; word timing per language;"
  echo "  Omnilingual (models/fairseq2, 3.7 GB) with the first recording that"
  echo "  needs it; Whisper's CPU copy (3 GB) only if a run falls back to it."
  # Inside bash install.sh, the installer says what comes next.
  [ -n "${A2I_FROM_INSTALL:-}" ] || echo "  Next: make doctor, then make dry-run"
}

# The environment every native command runs in.
enter() {
  [ -x "$VENV/bin/python" ] || die "not set up yet: run bash install.sh"
  [ "$(cat "$VENV/.lock-id" 2>/dev/null)" = "$(lock_id)" ] \
    || die "this version needs an updated environment: run make update"
  [ -x "$BIN/rclone" ] || die "rclone missing from $BIN: run make update"
  [ -f .env ] || die ".env missing: type 'make setup'"

  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a

  conf="${RCLONE_CONF:-./config/rclone.conf}"
  case "$conf" in /*) ;; *) conf="$REPO/${conf#./}" ;; esac
  [ -f "$conf" ] || die "rclone config not found: $conf"

  # Threads: whisperx's own default, as the predecessor script ran it.
  # NATIVE_THREADS in .env sets a number instead. An older .env may still
  # hold OMP_NUM_THREADS (from the retired Docker cap): it must not cap them.
  unset OMP_NUM_THREADS
  threads="${NATIVE_THREADS:-0}"

  # Data and state live in the one folder (config.home_dir).
  export AUDIO_TO_INSIGHT_HOME="$HOME_DIR"
  export AUDIO_TO_INSIGHT_CONFIG="$REPO/config/config.yaml"
  export AUDIO_TO_INSIGHT_RCLONE_CONF="$conf"
  export AUDIO_TO_INSIGHT_RUNTIME="native-macos"
  # The commit and its tag; where models and caches live (shared with the
  # VM's container: scripts/runtime_env.sh).
  a2i_code_version
  a2i_runtime_env "$MODELS" "$CACHE"
  export AUDIO_TO_INSIGHT_THREADS="$threads"
  export PYTHONPATH="$REPO/src"
  export PATH="$VENV/bin:$BIN:$PATH"
}

# The speaker model pack (modelpack.py): a model-pack folder in the code
# folder is checked and installed into $MODELS, so no Hugging Face token is
# needed. The same revision already installed is left alone.
install_pack() {
  [ -d "$REPO/model-pack" ] || return 0
  PYTHONPATH="$REPO/src" AUDIO_TO_INSIGHT_HOME="$HOME_DIR" \
    "$VENV/bin/python" -m audio_to_insight.modelpack install "$REPO/model-pack" \
    && ok "speaker model pack ready: no Hugging Face token needed" \
    || die "the model-pack folder is incomplete or damaged: ask for it again"
}

run() {
  if [ -x "$VENV/bin/python" ]; then install_pack; fi
  A2I_MODELS="$MODELS" bash scripts/ensure_hf_token.sh || exit 1
  enter
  for side in lid whispermlx omnilingual; do
    [ "$(cat "$HOME_DIR/venv-$side/.lock-id" 2>/dev/null)" = "$(side_lock_id "$side")" ] \
      || die "the $side environment is missing or old: run make update"
  done
  if [ "$threads" = 0 ]; then shown="whisperx default"; else shown="$threads"; fi
  echo "Native run: threads $shown, folder $HOME_DIR, code $AUDIO_TO_INSIGHT_GIT_SHA"
  # caffeinate keeps the Mac awake until the run ends.
  exec caffeinate -i "$VENV/bin/python" -m audio_to_insight --once "$@"
}

case "${1:-}" in
  setup) setup ;;
  dry-run) shift; run --dry-run "$@" ;;
  run) shift; run "$@" ;;
  bench|wer|warmup|new-project|forget-project|services|models)
    cmd="$1"; shift
    enter
    a2i_python_command "$VENV/bin/python" "scripts/native.sh" "$cmd" "$@" ;;
  logs) exec tail -f "$HOME_DIR/logs/pipeline.log" ;;
  model-pack)
    enter
    "$VENV/bin/python" -m audio_to_insight.modelpack make --out "$REPO/model-pack" \
      || exit 1
    echo "Now keep it with the code (once, and after a new revision):"
    echo "  git add model-pack && git commit -m 'chore: speaker model pack' && git push"
    ;;
  score)
    shift
    enter
    mkdir -p "$HOME_DIR/experiments"
    exec "$VENV/bin/python" -m audio_to_insight.score --csv "$HOME_DIR/experiments/scores.csv" "$@" ;;
  translate-file)
    shift
    [ -n "${1:-}" ] || die 'usage: make translate-file FILE="..._CORRECTED.docx" (or make translate-folder DIR="...")'
    enter
    # caffeinate keeps the Mac awake until the translation ends.
    exec caffeinate -i "$VENV/bin/python" -m audio_to_insight.translate "$@" ;;
  coding-eval)
    shift
    [ -n "${1:-}" ] || die 'usage: make coding-eval DIR="..." MODELS="..." CONTEXT="..."'
    enter
    # caffeinate keeps the Mac awake until the evaluation ends.
    exec caffeinate -i "$VENV/bin/python" -m analysis.coding_eval "$@" ;;
  demo)
    shift
    install_pack
    enter
    # caffeinate keeps the Mac awake until the demo ends.
    exec caffeinate -i "$VENV/bin/python" -m audio_to_insight.demo "$@" ;;
  translate-compare)
    shift
    [ -n "${2:-}" ] || die 'usage: make translate-compare DIR="..." MODELS="gemma4:e4b qwen3.5:9b"'
    dir="$1"; models="$2"; shift 2
    enter
    # One caffeinate for the whole comparison: the Mac stays awake from the
    # first model to the last. Ollama unless the arguments name another
    # backend (--backend blablador: the last --backend counts). Each model writes into DIR/compare/<model>/;
    # a model whose files are there already is skipped (finished files are
    # never overwritten), and one that fails does not stop the others.
    export VENV HOME_DIR
    # shellcheck disable=SC2016
    exec caffeinate -i bash -c '
      dir="$1"; models="$2"; shift 2
      for model in $models; do
        out="$dir/compare/$(printf %s "$model" | tr ":/" "__")"
        mkdir -p "$out"
        echo "=== $model -> $out"
        start=$(date +%s)
        "$VENV/bin/python" -m audio_to_insight.translate "$dir" --backend ollama \
          --model "$model" --out-dir "$out" "$@" || echo "    ($model: see above)"
        echo "    $model: $(( $(date +%s) - start )) s"
      done
      echo "Done. One row per file in $HOME_DIR/state/translation.jsonl (model, seconds, flagged lines)."
      "$VENV/bin/python" -m audio_to_insight.notify "audio-to-insight" "Model comparison finished: $(echo $models | wc -w | tr -d " ") model(s)"
    ' bash "$dir" "$models" "$@" ;;
  *) echo "Usage: scripts/native.sh setup | dry-run | run [-v] | bench | logs | wer | score ARGS | warmup [--force] | translate-file FILE-OR-FOLDER | translate-compare DIR MODELS | coding-eval DIR ARGS | demo ARGS | model-pack | new-project NAME | forget-project NAME"; exit 1 ;;
esac

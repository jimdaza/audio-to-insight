# shellcheck shell=bash
# =============================================================================
#  The environment every pipeline command runs in, on the Mac
#  (scripts/native.sh) and in the VM's container (scripts/container.sh): one
#  list, so the two cannot drift apart.
#
#    a2i_runtime_env MODELS CACHE   where models and caches live
#    a2i_code_version               AUDIO_TO_INSIGHT_GIT_SHA and _GIT_TAG
#    a2i_python_command PYTHON USAGE CMD [ARGS]
#                                   the commands that are the same on both
# =============================================================================

a2i_runtime_env() {
  local models="$1" cache="$2"
  export HF_HOME="$models/huggingface"
  export TORCH_HOME="$models/torch"
  # whisperx's alignment fetches NLTK's sentence splitter (punkt_tab) on
  # first use; kept with the other models, not in ~/nltk_data. NLTK writes
  # there only if the folder exists.
  export NLTK_DATA="$models/nltk_data"
  mkdir -p "$NLTK_DATA"
  export XDG_CACHE_HOME="$cache"
  # Omnilingual's model, with the other models (fairseq2 reads this).
  export FAIRSEQ2_CACHE_DIR="$models/fairseq2"
  # A Conda shell ("(base)") makes fairseq2 look for libsndfile only inside
  # Conda and miss the system's (seen in the owner's try-out). The pipeline
  # uses no Conda, so its variables are dropped.
  unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PROMPT_MODIFIER \
    CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M
  export MPLCONFIGDIR="$cache/matplotlib"
  export PYTHONUNBUFFERED=1
}

# The commit, "-dirty" when tracked code was changed and not committed (a
# thesis run must name the exact code), and its release tag if it has one.
# A copy without git (make bundle's zip, the VM's image) has a VERSION file
# that says both.
a2i_code_version() {
  local sha tag
  if command -v git >/dev/null 2>&1 && sha="$(git rev-parse --short HEAD 2>/dev/null)"; then
    git diff --quiet HEAD -- 2>/dev/null || sha="$sha-dirty"
    tag="$(git describe --tags --exact-match 2>/dev/null || true)"
  else
    sha="$(awk 'NR==1 {print $1}' VERSION 2>/dev/null)"
    tag="$(awk 'NR==1 && $2 != "dev" {print $2}' VERSION 2>/dev/null)"
  fi
  export AUDIO_TO_INSIGHT_GIT_SHA="${sha:-unknown}"
  export AUDIO_TO_INSIGHT_GIT_TAG="${tag:-}"
}

# The commands that are the same on the Mac and in the VM's container, run
# with that machine's Python (each script first sets up its environment).
# USAGE is how the person types the command there. Returns 1 for any other
# command, so the caller handles it.
a2i_python_command() {
  local py="$1" usage="$2" cmd="$3" name
  shift 3
  case "$cmd" in
    bench) exec "$py" -m audio_to_insight.bench ;;
    wer) exec "$py" -m audio_to_insight --wer ;;
    # The language-model services (config/services.yaml) and whether they
    # agree: keys, models offered, the model behind an alias. No text sent.
    services) exec "$py" -m audio_to_insight.services --check "$@" ;;
    # Every model a service offers, with what the pipeline makes of it.
    models) exec "$py" -m audio_to_insight.services --models "$@" ;;
    warmup) exec "$py" -m audio_to_insight.warmup "$@" ;;
    new-project)
      [ -n "${1:-}" ] || { echo "usage: $usage new-project \"Project name\"" >&2; exit 1; }
      exec "$py" -m audio_to_insight --new-project "$1" ;;
    forget-project)
      [ -n "${1:-}" ] || { echo "usage: $usage forget-project NAME [--drop-bench] [--confirm]" >&2; exit 1; }
      name="$1"; shift
      exec "$py" -m audio_to_insight --forget-project "$name" "$@" ;;
  esac
  return 1
}

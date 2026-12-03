#!/usr/bin/env bash
# =============================================================================
#  The pipeline inside the Linux VM's container (vm/Dockerfile): the
#  counterpart of scripts/native.sh on the Mac. It installs nothing: the
#  image holds the program, every Python environment, ffmpeg and rclone.
#  scripts/vm.sh on the VM starts the container with one of these commands.
#
#  The same folder layout as on the Mac (scripts/paths.sh), inside the
#  container at /srv/audio-to-insight:
#    app/       the program (in the image, read only)
#    system/    models, working files, logs, timing data (the VM's folder,
#               mounted; the pipeline's user owns it)
#    settings/  .env, config/config.yaml, config/rclone.conf, and ca.crt if
#               the network needs one (the VM's folder, mounted read only
#               except for setup)
#
#    run [-v] [--engine E]  process what is waiting (the timer's command):
#                           recordings, then the reviewed transcripts to translate
#    translate              only the translations waiting
#    code                   only the AI coding waiting
#    dry-run                read only: what would be processed
#    setup                  the logins (scripts/setup.sh), into settings/
#    doctor                 is everything ready? (checks only)
#    warmup [--force]       the speech test
#    demo [--backend B]     the whole pipeline on two public-domain readings
#    bench | wer | new-project NAME | forget-project NAME [...] | shell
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
# shellcheck source=scripts/paths.sh
. "$REPO/scripts/paths.sh"
# shellcheck source=scripts/runtime_env.sh
. "$REPO/scripts/runtime_env.sh"

[ -n "${AUDIO_TO_INSIGHT_ENVS:-}" ] || die "this script runs inside the VM's container; on the VM, type: sudo scripts/vm.sh"
ENVS="$AUDIO_TO_INSIGHT_ENVS"
VENV="$ENVS/venv"
BIN=/opt/audio-to-insight/bin
SETTINGS="${A2I_SETTINGS:-$A2I_TOP/settings}"
MODELS="$HOME_DIR/models"
CACHE="$HOME_DIR/cache"

# The system folder must be the VM's own (mounted), writable for this user.
touch "$HOME_DIR/.writable" 2>/dev/null && rm -f "$HOME_DIR/.writable" \
  || die "the system folder $HOME_DIR is not writable for the pipeline's user (uid $(id -u)); on the VM, type: sudo scripts/vm.sh install"
mkdir -p "$MODELS" "$CACHE/tmp" "$HOME_DIR/staging" "$HOME_DIR/logs" \
  "$HOME_DIR/state" "$HOME_DIR/home" || die "could not create the folders in $HOME_DIR"
# Libraries that write to ~ or the temporary folder write into system/, on
# disk: the image is read only and /tmp is small.
export HOME="$HOME_DIR/home"
export TMPDIR="$CACHE/tmp"

# Debian's certificates, named explicitly: the image's Python looks first
# for /etc/ssl/cert.pem, which Debian does not have (2026-10-29).
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
# A network that intercepts TLS (a company proxy) needs its certificate:
# settings/ca.crt, added to Debian's own for every download, Nextcloud and
# the DKFZ API.
if [ -s "$SETTINGS/ca.crt" ]; then
  cat /etc/ssl/certs/ca-certificates.crt "$SETTINGS/ca.crt" > "$CACHE/ca-bundle.crt" \
    || die "could not read $SETTINGS/ca.crt"
  export SSL_CERT_FILE="$CACHE/ca-bundle.crt" REQUESTS_CA_BUNDLE="$CACHE/ca-bundle.crt" \
    CURL_CA_BUNDLE="$CACHE/ca-bundle.crt"
fi

# The environment every command runs in.
enter() {
  [ -x "$VENV/bin/python" ] || die "the image has no Python environment: rebuild it (sudo scripts/vm.sh build)"
  [ -f "$SETTINGS/.env" ] || die "no settings yet: type: sudo scripts/vm.sh setup"
  set -a
  # shellcheck disable=SC1091
  . "$SETTINGS/.env"
  set +a
  conf="$SETTINGS/config/rclone.conf"
  [ -f "$conf" ] || die "rclone config not found: $conf (sudo scripts/vm.sh setup)"
  [ -f "$SETTINGS/config/config.yaml" ] || die "config.yaml not found in $SETTINGS/config (sudo scripts/vm.sh setup)"
  # Threads: whisperx's own default, as on the Mac; NATIVE_THREADS in .env
  # sets a number instead.
  unset OMP_NUM_THREADS
  threads="${NATIVE_THREADS:-0}"
  export AUDIO_TO_INSIGHT_HOME="$HOME_DIR"
  export AUDIO_TO_INSIGHT_CONFIG="$SETTINGS/config/config.yaml"
  export AUDIO_TO_INSIGHT_RCLONE_CONF="$conf"
  export AUDIO_TO_INSIGHT_RUNTIME="docker-linux"
  export AUDIO_TO_INSIGHT_THREADS="$threads"
  a2i_code_version
  a2i_runtime_env "$MODELS" "$CACHE"
  # NLTK's sentence splitter comes with the image (vm/Dockerfile): NLTK
  # refuses to download it through a proxy.
  export NLTK_DATA="/opt/audio-to-insight/nltk_data:$NLTK_DATA"
  export PYTHONPATH="$REPO/src"
  export PATH="$VENV/bin:$BIN:$PATH"
}

# The speaker model pack came with the code: checked and installed into
# system/models (the same revision is left alone), so no token is needed.
install_pack() {
  [ -d "$REPO/model-pack" ] || return 0
  PYTHONPATH="$REPO/src" AUDIO_TO_INSIGHT_HOME="$HOME_DIR" \
    "$VENV/bin/python" -m audio_to_insight.modelpack install "$REPO/model-pack" >/dev/null \
    || die "the image's model-pack folder is incomplete or damaged: rebuild it (sudo scripts/vm.sh build)"
}

case "${1:-}" in
  run|dry-run|translate|code)
    what="$1"; shift
    install_pack
    enter
    [ "$what" = dry-run ] && set -- --dry-run "$@"
    [ "$what" = translate ] && set -- --translate-only "$@"
    [ "$what" = code ] && set -- --code-only "$@"
    echo "Container run: code $AUDIO_TO_INSIGHT_GIT_SHA, folder $HOME_DIR"
    exec "$VENV/bin/python" -m audio_to_insight --once "$@" ;;
  setup)
    [ -t 0 ] || die "setup asks questions: run it in a terminal (sudo scripts/vm.sh setup)"
    mkdir -p "$SETTINGS/config" 2>/dev/null && [ -w "$SETTINGS/config" ] \
      || die "the settings folder $SETTINGS is not writable here (sudo scripts/vm.sh setup mounts it so)"
    export PATH="$VENV/bin:$BIN:$PATH"
    A2I_SETTINGS="$SETTINGS" A2I_NEXTCLOUD_ONLY=1 A2I_CONTAINER=1 exec bash scripts/setup.sh ;;
  service)
    [ -t 0 ] || die "service asks a question: run it in a terminal (sudo scripts/vm.sh service)"
    [ -w "$SETTINGS" ] || die "the settings folder $SETTINGS is not writable here (sudo scripts/vm.sh service mounts it so)"
    A2I_SETTINGS="$SETTINGS" A2I_CONTAINER=1 exec bash scripts/service.sh ;;
  doctor)
    install_pack
    export PATH="$VENV/bin:$BIN:$PATH"
    A2I_SETTINGS="$SETTINGS" A2I_CONTAINER=1 exec bash scripts/doctor.sh ;;
  demo)
    shift
    install_pack
    enter
    exec "$VENV/bin/python" -m audio_to_insight.demo "$@" ;;
  bench|wer|warmup|new-project|forget-project|services|models)
    cmd="$1"; shift
    [ "$cmd" = warmup ] && install_pack
    enter
    a2i_python_command "$VENV/bin/python" "sudo scripts/vm.sh" "$cmd" "$@" ;;
  shell)
    enter
    exec bash ;;
  *) echo "Usage: container.sh run [-v] | dry-run | translate | code | demo | setup | doctor | warmup [--force] | bench | wer | new-project NAME | forget-project NAME | shell"; exit 1 ;;
esac

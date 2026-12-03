#!/usr/bin/env bash
# Is this machine ready to run the pipeline? Checks only; changes nothing.
#
# Checks the Mac setup (scripts/native.sh), the credentials, and, live and
# read only, that Nextcloud and Hugging Face accept them. Runs under bash 3.2
# (macOS's own) and newer.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; FAILED=1; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }
FAILED=0
OS="$(uname -s)"

# float32 large-v3 plus alignment and diarization: about 12 GB at the peak
# (see CLAUDE.md, "Transcription", Memory). bench rows record the real peak.
NEED_GB=12

echo "audio-to-insight doctor"
echo
echo "Platform"
# shellcheck source=scripts/paths.sh
. "./scripts/paths.sh"
# Where the settings are: the code folder on a Mac, the settings folder in
# the Linux VM's container (scripts/container.sh sets both).
SETTINGS="${A2I_SETTINGS:-.}"
if [ -n "${A2I_CONTAINER:-}" ]; then
  # The Linux VM: everything but the models is in the image.
  ENVS="${AUDIO_TO_INSIGHT_ENVS:-/opt/audio-to-insight/envs}"
  RCLONE=/opt/audio-to-insight/bin/rclone
  ok "$(sed -n 's/^PRETTY_NAME="\(.*\)"/\1/p' /etc/os-release) $(cat /etc/debian_version 2>/dev/null), $(uname -m), in the VM's container"
  echo
  echo "Pipeline folder ($HOME_DIR)"
  if touch "$HOME_DIR/.writable" 2>/dev/null; then
    rm -f "$HOME_DIR/.writable"; ok "folder present and writable"
  else
    bad "folder missing or not writable. On the VM, type: sudo scripts/vm.sh install"
  fi
  command -v ffmpeg >/dev/null 2>&1 && ok "ffmpeg present" || bad "ffmpeg missing: rebuild the image (sudo scripts/vm.sh build)"
  for env in venv:pipeline venv-lid:lid venv-omnilingual:omnilingual; do
    name="${env%%:*}" lock="requirements/${env#*:}.linux.lock.txt"
    if [ "$(cat "$ENVS/$name/.lock-id" 2>/dev/null)" = "$(lock_hash "$lock")" ]; then
      ok "$name matches its pins ($lock)"
    else
      bad "$name does not match $lock: rebuild the image (sudo scripts/vm.sh build)"
    fi
  done
  pin="$(sed -n 's/^RCLONE_PIN=//p' scripts/native.sh)"
  if "$RCLONE" version 2>/dev/null | head -1 | grep -q "v$pin\$"; then
    ok "rclone $pin (pinned)"
  else
    bad "rclone $pin missing from the image: rebuild it (sudo scripts/vm.sh build)"
  fi
  # Whisper float32 peaks at about 13.4 GB while it loads (measured in the
  # image, 2026-10-29): memory and swap together must hold it, or every run
  # is stopped there.
  read -r MEM_GB PEAK_GB < <("$ENVS/venv/bin/python" -c 'import sys; sys.path.insert(0, "src"); from audio_to_insight import platforms; print(int(platforms.memory_gb()), int(platforms.memory_and_swap_gb()))' 2>/dev/null || echo "0 0")
  if [ "${PEAK_GB:-0}" -ge 14 ]; then
    ok "${MEM_GB} GB memory and $(( PEAK_GB - MEM_GB )) GB swap for the container"
  else
    bad "${MEM_GB} GB memory and $(( ${PEAK_GB:-0} - MEM_GB )) GB swap for the container: loading Whisper needs about 14 GB together. Swap: sudo scripts/vm.sh install offers it; then SWAP in settings/vm.conf"
  fi
else
  if [ "$OS" != "Darwin" ]; then
    bad "$OS: audio-to-insight runs on macOS only (Apple Silicon)"
    echo; echo "Not ready."; exit 1
  fi
  ok "$OS $(uname -m)"

  echo
  echo "The folder ($A2I_TOP)"
  here="$(pwd -P)"
  if [ "$here" = "$(cd "$A2I_APP" 2>/dev/null && pwd -P)" ]; then
    ok "program in app/"
  else
    warn "the program is in $here, not $A2I_APP. To tidy: make unschedule (if scheduled), then"
    warn "  mv \"$here\" \"$A2I_APP\" && cd \"$A2I_APP\" && bash install.sh"
  fi
  echo
  echo "Pipeline folder ($HOME_DIR)"
  [ "$(uname -m)" = "arm64" ] || bad "Intel Mac: audio-to-insight needs Apple Silicon (M1 or later); its pinned packages have no Intel build"
  if [ -d "$HOME_DIR" ]; then ok "folder present"; else bad "folder missing. type: bash install.sh"; fi
  for tool in uv ffmpeg; do
    command -v "$tool" >/dev/null 2>&1 && ok "$tool present" || bad "$tool missing. type: bash install.sh"
  done
  brew list --versions libsndfile >/dev/null 2>&1 && ok "libsndfile present (Omnilingual)" \
    || bad "libsndfile missing (Omnilingual needs it). Type: make update (if Homebrew belongs to another account, that person types: brew install libsndfile)"
  if [ -x "$HOME_DIR/venv/bin/python" ]; then
    want="$(lock_hash requirements/pipeline.in requirements/pipeline.lock.txt)"
    if [ "$(cat "$HOME_DIR/venv/.lock-id" 2>/dev/null)" = "$want" ]; then
      ok "Python environment matches the pinned versions"
    else
      bad "Python environment is from an older version. type: make update"
    fi
  else
    bad "Python environment missing. type: bash install.sh"
  fi
  for side in lid whispermlx omnilingual; do
    want="$(lock_hash "requirements/$side.lock.txt")"
    if [ "$(cat "$HOME_DIR/venv-$side/.lock-id" 2>/dev/null)" = "$want" ]; then
      ok "venv-$side matches its pins"
    else
      bad "venv-$side missing or old. type: make update"
    fi
  done
  pin="$(sed -n 's/^RCLONE_PIN=//p' scripts/native.sh)"
  if "$HOME_DIR/bin/rclone" version 2>/dev/null | head -1 | grep -q "v$pin\$"; then
    ok "rclone $pin (pinned)"
  else
    bad "pinned rclone $pin missing from $HOME_DIR/bin. type: make update"
  fi
  RCLONE="$HOME_DIR/bin/rclone"
  MEM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
  if [ "$MEM_GB" -ge 16 ]; then
    ok "${MEM_GB} GB memory"
  else
    warn "${MEM_GB} GB memory; a float32 run peaks at about ${NEED_GB} GB. Close other apps."
  fi
fi

echo
echo "Configuration"
if [ -n "${A2I_CONTAINER:-}" ]; then SETUP="sudo scripts/vm.sh setup"; else SETUP="make setup"; fi
[ -f "$SETTINGS/.env" ] && ok ".env present" || bad ".env missing. type: $SETUP"
CONF="$SETTINGS/config/rclone.conf"
[ -f "$CONF" ] && ok "rclone.conf present" || bad "rclone.conf missing. type: $SETUP"
[ -f "$SETTINGS/config/config.yaml" ] && ok "config.yaml present" \
  || bad "config.yaml missing. type: $SETUP"

# Projects in a folder on this Mac (an rclone alias remote), or in Nextcloud.
LOCAL_DIR=""
if [ -f "$CONF" ] && grep -q '^type = alias' "$CONF"; then
  LOCAL_DIR="$(sed -n 's/^remote = //p' "$CONF" | head -1)"
fi

if [ -f "$SETTINGS/.env" ]; then
  # shellcheck disable=SC1091
  set -a; . "$SETTINGS/.env" 2>/dev/null; set +a
  PACK_FILE="$HOME_DIR/models/pyannote/speaker-diarization-community-1/PACK.json"
  if [ -f "$PACK_FILE" ]; then
    rev="$(sed -n 's/.*"revision": "\([0-9a-f]\{12\}\).*/\1/p' "$PACK_FILE" | head -1)"
    ok "speaker model pack installed (revision ${rev:-?}): no Hugging Face token needed"
    HF_TOKEN=""
  else
    case "${HF_TOKEN:-}" in
      hf_x*|"") bad "HF_TOKEN is unset or still the placeholder (or put the model-pack folder into the code folder and type: make update)" ;;
      *)        ok "HF_TOKEN set" ;;
    esac
  fi
  if [ -n "$LOCAL_DIR" ]; then
    ok "projects in a folder on this Mac, no Nextcloud"
  else
    case "${NEXTCLOUD_APP_PASSWORD:-}" in
      CHANGEME|"") bad "NEXTCLOUD_APP_PASSWORD is unset or still the placeholder" ;;
      *)           ok "Nextcloud credentials set" ;;
    esac
  fi
fi

echo
echo "Live checks (read only)"
if [ -n "${HF_TOKEN:-}" ]; then
  # One byte of the gated model's config: 200/206/302 means access granted.
  # The token goes on stdin, never on the command line.
  code=$(printf 'Authorization: Bearer %s\n' "$HF_TOKEN" | curl -sS -o /dev/null -r 0-0 \
    -w '%{http_code}' -H @- \
    "https://huggingface.co/pyannote/speaker-diarization-community-1/resolve/main/config.yaml" \
    2>/dev/null)
  case "$code" in
    200|206|302) ok "Hugging Face: diarization model accessible" ;;
    401|403) bad "Hugging Face: no access to pyannote/speaker-diarization-community-1 (HTTP $code). Accept its terms: https://hf.co/pyannote/speaker-diarization-community-1" ;;
    *) warn "Hugging Face: could not check (HTTP ${code:-none}); offline?" ;;
  esac
fi
if [ -n "$LOCAL_DIR" ]; then
  if [ -d "$LOCAL_DIR" ] && [ -w "$LOCAL_DIR" ]; then
    n=$(find "$LOCAL_DIR" -maxdepth 4 -name audio-to-insight.project 2>/dev/null | wc -l | tr -d ' ')
    ok "projects folder $LOCAL_DIR ($n project(s) found)"
    if [ "$(cd "$LOCAL_DIR" && pwd -P)" != "$(cd "$A2I_WORKSPACE" 2>/dev/null && pwd -P)" ]; then
      warn "the projects are not in $A2I_WORKSPACE yet. To tidy: make move-workspace"
    fi
  else
    bad "projects folder $LOCAL_DIR is missing or not writable (disk not connected? make setup to choose another)"
  fi
elif [ -f "$CONF" ] && [ -n "${NEXTCLOUD_APP_PASSWORD:-}" ] && command -v "$RCLONE" >/dev/null 2>&1; then
  pass="$("$RCLONE" obscure - <<<"$NEXTCLOUD_APP_PASSWORD" 2>/dev/null)"
  if RCLONE_CONFIG_NC_PASS="$pass" "$RCLONE" --config "$CONF" lsd nc: --max-depth 1 >/dev/null 2>&1; then
    ok "Nextcloud reachable and accepts the credentials"
  else
    bad "Nextcloud: cannot list the account. Check the app password and URL (make setup)"
  fi
fi

# Translation and coding (optional): the DKFZ API answers only inside DKFZ's
# network; Blablador from anywhere. One check for every service, from config/services.yaml (the same as make
# services): the key works and the service still offers the models the
# pipeline names, with the model behind an alias. No interview text is sent.
SERVICES_PY="${ENVS:-$HOME_DIR}/venv/bin/python"
echo "  this machine translates and codes with: ${AUDIO_TO_INSIGHT_BACKEND:-dkfz} (make setup chooses)"
if [ ! -x "$SERVICES_PY" ]; then
  warn "services not checked yet: the environment is not built ($SETUP)"
else
  PYTHONPATH=src "$SERVICES_PY" -m audio_to_insight.services --check --brief
  case $? in
    0) ;;
    1) FAILED=1 ;;
    *) bad "config/services.yaml cannot be read (see above; docs/MAINTENANCE.md)" ;;
  esac
fi

echo
echo "Speech test (English and German models on this machine)"
TEST_STATE="$HOME_DIR/state/speech-test.json"
if [ -n "${A2I_CONTAINER:-}" ]; then WARMUP="sudo scripts/vm.sh warmup"; else WARMUP="make warmup"; fi
if grep -qs '"passed": true' "$TEST_STATE"; then
  ok "passed on $(sed -n 's/.*"tested_at": "\([0-9-]*\)T.*/\1/p' "$TEST_STATE" | head -1)"
elif [ -f "$TEST_STATE" ]; then
  warn "did not pass last time: $WARMUP (on a network that allows downloads)"
else
  warn "not run yet: $WARMUP (on a network that allows downloads; at DKFZ not Dienst)"
fi

echo
echo "Versions (recorded in every bench row; pin everything)"
for env in venv venv-lid venv-whispermlx venv-omnilingual; do
  py="${ENVS:-$HOME_DIR}/$env/bin/python"
  [ -x "$py" ] && echo "  $env: Python $("$py" -c 'import platform; print(platform.python_version())' 2>/dev/null)"
done
echo "  ffmpeg: $(ffmpeg -version 2>/dev/null | head -1 | awk '{print $3}')"
echo "  uv: $(uv --version 2>/dev/null | awk '{print $2}')"
if [ -n "${A2I_CONTAINER:-}" ]; then
  echo "  libsndfile: $(dpkg-query -W -f='${Version}' libsndfile1 2>/dev/null)"
else
  echo "  libsndfile: $(brew list --versions libsndfile 2>/dev/null | awk '{print $NF}')"
fi
if command -v git >/dev/null 2>&1 && git rev-parse --git-dir >/dev/null 2>&1; then
  code="$(git rev-parse --short HEAD) $(git describe --tags --exact-match 2>/dev/null)"
  git diff --quiet HEAD -- 2>/dev/null || code="$code (uncommitted changes: rows say -dirty)"
else
  code="$(head -1 VERSION 2>/dev/null)"
  [ -n "${A2I_CONTAINER:-}" ] && code="$code (the image)" || code="$code (zip copy)"
fi
echo "  code: $code"

echo
echo "Disk"
DDIR="$HOME_DIR"
if [ -d "$DDIR" ]; then
  AVAIL=$(( $(df -Pk "$DDIR" 2>/dev/null | awk 'NR==2 {print $4}') / 1048576 ))
  # The same numbers as docs/INSTALL.md: about 15 GB of models, downloaded
  # on the first runs, plus room for the recordings being processed.
  [ "$AVAIL" -gt 20 ] && ok "${AVAIL} GB free at $DDIR" \
    || warn "${AVAIL} GB free at $DDIR. The models take about 15 GB (downloaded on the first runs), plus room for the audio being processed."
else
  bad "$DDIR does not exist. type: ${A2I_CONTAINER:+sudo scripts/vm.sh install}${A2I_CONTAINER:-bash install.sh}"
fi

echo
[ $FAILED -eq 0 ] && echo "Ready." || { echo "Not ready. Fix the items above."; exit 1; }

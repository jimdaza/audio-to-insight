#!/usr/bin/env bash
# =============================================================================
#  audio-to-insight on the Linux VM (Debian, CPU only; docs/VM.md): every
#  command an administrator types, as root. The pipeline runs in Docker
#  (vm/Dockerfile), one run at a time, started by a systemd timer; it is
#  never a resident service (owner's decision, 2026-10-26).
#
#    sudo scripts/vm.sh install          once: checks, folders, image, login,
#                                        speech test, schedule (again: resumes)
#    sudo scripts/vm.sh update           git pull, a new image, the speech test
#                                        if the engines changed, the doctor
#    sudo scripts/vm.sh build            the image from the committed code
#    sudo scripts/vm.sh rollback         back to the image before the last build
#    sudo scripts/vm.sh setup            the Nextcloud login and the translation service
#    sudo scripts/vm.sh service          the translation service alone
#    sudo scripts/vm.sh doctor | dry-run | run [-v] [--engine E] | warmup [--force]
#    sudo scripts/vm.sh translate        only the reviewed transcripts waiting
#                                        (every run translates them too)
#    sudo scripts/vm.sh code             only the AI coding waiting (likewise)
#    sudo scripts/vm.sh demo [--backend B]  the whole pipeline on public audio
#    sudo scripts/vm.sh schedule [MINUTES] | unschedule | status | logs
#    sudo scripts/vm.sh bench | wer | services | models | new-project NAME | forget-project NAME [...]
#    sudo scripts/vm.sh shell            a shell in the container, to look around
#
#  On the VM, the same layout as on a Mac (scripts/paths.sh), in
#  /srv/audio-to-insight (A2I_VM_TOP moves it):
#    app/       this repository, a git clone; the image is built from it
#    system/    models, working files, logs, timing data; the container's
#               user (uid 10001) owns it
#    settings/  .env, config/config.yaml, config/rclone.conf, vm.conf, the
#               image in use; ca.crt if the network needs one
# =============================================================================
set -uo pipefail

ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }
die()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; exit 1; }
bold() { printf '\033[1m%s\033[0m\n' "$1"; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/ask.sh
. "$REPO/scripts/ask.sh"

TOP="${A2I_VM_TOP:-/srv/audio-to-insight}"
SYSTEM="$TOP/system"
SETTINGS="$TOP/settings"
# Inside the container: the same paths (scripts/container.sh).
INSIDE=/srv/audio-to-insight
# The container's user (vm/Dockerfile): owns system/ and settings/.
UID_GID=10001:10001
NAME=audio-to-insight-run
UNIT=audio-to-insight
UNIT_DIR="${A2I_UNIT_DIR:-/etc/systemd/system}"

# settings/vm.conf: this VM's own choices, written once by install.
MEMORY=""
SWAP=8g
EVERY=60
NETWORK=bridge
load_conf() {
  if [ -f "$SETTINGS/vm.conf" ]; then
    # shellcheck disable=SC1091
    . "$SETTINGS/vm.conf"
  fi
  [ -n "$MEMORY" ] || MEMORY="$(default_memory)g"
  [[ "$MEMORY" =~ ^[0-9]+g$ && "$SWAP" =~ ^[0-9]+g$ ]] \
    || die "MEMORY and SWAP in $SETTINGS/vm.conf are whole gigabytes, like 14g and 8g"
}

# Whisper large-v3 in float32 on the CPU peaks at about 12.5 GB while it
# loads (CTranslate2 turns its float16 file into float32 in memory; 2026-10-29,
# measured in the image), about 4 GB above what it then keeps. On a 16 GB VM
# that transient spills to swap for a few seconds instead of the run being
# stopped: the container may use SWAP beyond MEMORY.
SWAP_FILE=/swapfile
swap_gb() { echo $(( $(awk '/^SwapTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0) / 1048576 )); }

# The VM's memory minus 2 GB for the system, at least 8 GB.
default_memory() {
  local kb
  kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null)"
  local gb=$(( ${kb:-0} / 1048576 - 2 ))
  [ "$gb" -ge 8 ] || gb=8
  echo "$gb"
}

need_root() {
  [ "$(id -u)" = 0 ] || die "as root: sudo scripts/vm.sh ${CMD:-}"
}

need_docker() {
  command -v docker >/dev/null 2>&1 \
    || die "Docker is missing. Type: sudo apt-get install docker.io docker-buildx (or: sudo scripts/vm.sh install)"
  docker info >/dev/null 2>&1 \
    || die "Docker does not answer. Type: sudo systemctl start docker"
}

image() {
  local img
  img="$(head -1 "$SETTINGS/image" 2>/dev/null)"
  [ -n "$img" ] || die "no image built yet. Type: sudo scripts/vm.sh build"
  docker image inspect "$img" >/dev/null 2>&1 \
    || die "the image $img is gone. Type: sudo scripts/vm.sh build"
  echo "$img"
}

# What every container gets: the pipeline's own user, a read-only image,
# no privileges, a memory limit with some swap (a run that needs more is
# stopped by it, not the VM), the VM's folders, the time zone, the proxy if
# there is one.
container_args() {
  local settings_mode="$1" img="$2"
  ARGS=(
    --rm --name "$NAME" --user "$UID_GID"
    --read-only --tmpfs "/tmp:rw,nosuid,nodev,size=512m"
    --cap-drop ALL --security-opt no-new-privileges
    --memory "$MEMORY" --memory-swap "$(( ${MEMORY%g} + ${SWAP%g} ))g" --pids-limit 4096
    --network "$NETWORK" --stop-timeout 120
    -v "$SYSTEM:$INSIDE/system"
    -v "$SETTINGS:$INSIDE/settings:$settings_mode"
    -e "AUDIO_TO_INSIGHT_IMAGE=$(docker image inspect -f '{{.Id}}' "$img")"
    # The VM's own name: a container's is random, new with every run, so
    # each run was a new machine (lock notes, Processing/_machines/).
    -e "HOSTNAME_OVERRIDE=$(hostname)"
  )
  [ -f /etc/localtime ] && ARGS+=(-v /etc/localtime:/etc/localtime:ro)
  local var
  for var in HTTPS_PROXY HTTP_PROXY NO_PROXY https_proxy http_proxy no_proxy; do
    [ -n "${!var:-}" ] && ARGS+=(-e "$var=${!var}")
  done
  # A terminal only when someone is watching: transcribed lines are shown
  # only then (never in the journal).
  if [ -t 0 ] && [ -t 1 ]; then ARGS+=(-it); fi
}

# Files someone created as root in system/ would stop the pipeline's user.
fix_owner() {
  if [ -n "$(find "$SYSTEM" "$SETTINGS" ! -user 10001 -print -quit 2>/dev/null)" ]; then
    chown -R "$UID_GID" "$SYSTEM" "$SETTINGS" || die "could not give $SYSTEM to the pipeline's user"
  fi
}

in_container() {  # MODE (ro|rw) COMMAND [ARGS...]
  local mode="$1"; shift
  local img
  img="$(image)" || exit 1
  if docker ps -q --filter "name=^${NAME}\$" | grep -q .; then
    echo "  A run is going (docker ps shows $NAME); nothing started. The next"
    echo "  run comes with the timer, or type the command again later."
    exit 0
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true  # one left over from a crash
  fix_owner
  container_args "$mode" "$img"
  exec docker run "${ARGS[@]}" "$img" "$@"
}

cmd_build() {
  need_root; need_docker
  command -v git >/dev/null 2>&1 || die "git is missing: sudo apt-get install git"
  git -C "$REPO" diff --quiet HEAD -- 2>/dev/null || {
    echo "  Uncommitted changes to the code: the image would not match its"
    echo "  version. Commit them, or undo them (git -C $REPO stash), first."
    exit 1; }
  docker buildx version >/dev/null 2>&1 \
    || die "Docker's build tool is missing. Type: sudo apt-get install docker-buildx"
  local sha tag ctx img
  sha="$(git -C "$REPO" rev-parse --short HEAD)"
  tag="$(git -C "$REPO" describe --tags --exact-match 2>/dev/null || echo dev)"
  img="audio-to-insight:$sha"
  ctx="$(mktemp -d)"
  # Only the committed code, plus the VERSION file that names it (the
  # image has no git): nothing untracked can enter the image.
  git -C "$REPO" archive --format=tar HEAD | tar -x -C "$ctx" || { rm -rf "$ctx"; die "git archive failed"; }
  printf '%s %s %s\n' "$sha" "$tag" "$(date -u +%Y-%m-%d)" > "$ctx/VERSION"
  # The build runs on BuildKit's own default network: BuildKit refuses
  # bridge by name ("network mode \"bridge\" not supported by buildkit",
  # Debian 13, buildx 0.13.1, found 2026-12-10). Only bridge is mapped;
  # host, none and a custom network pass through. The container still
  # runs on $NETWORK (bridge is valid for docker run).
  local build=(--network "${NETWORK/bridge/default}" -f "$ctx/vm/Dockerfile" -t "$img")
  [ -s "$SETTINGS/ca.crt" ] && build+=(--secret "id=ca,src=$SETTINGS/ca.crt")
  local var
  for var in HTTPS_PROXY HTTP_PROXY NO_PROXY https_proxy http_proxy no_proxy; do
    [ -n "${!var:-}" ] && build+=(--build-arg "$var=${!var}")
  done
  # The pinned base first, tried three times: Docker Hub limits anonymous
  # pulls (429 Too Many Requests, seen 2026-10-29), and a pulled base is
  # not asked for again.
  local base attempt
  base="$(sed -n 's/^ARG BASE=//p' "$ctx/vm/Dockerfile")"
  for attempt in 1 2 3; do
    docker image inspect "$base" >/dev/null 2>&1 && break
    docker pull -q "$base" >/dev/null && break
    if [ "$attempt" = 3 ]; then
      rm -rf "$ctx"
      die "could not get the base image $base from Docker Hub (a limit or the network); try again in an hour, or log in: docker login"
    fi
    echo "  Docker Hub did not hand out the base image; trying again in $(( attempt * 60 )) s..."
    sleep $(( attempt * 60 ))
  done
  echo "  Building $img (the first time: about 20 minutes and 8 GB of downloads)..."
  if ! docker buildx build --load "${build[@]}" "$ctx"; then
    rm -rf "$ctx"
    echo "  The build stopped (see above). If a download failed, the network may"
    echo "  block it: a proxy goes into settings/vm.conf (HTTPS_PROXY=...), a"
    echo "  company certificate into settings/ca.crt; then type the command again."
    die "image not built; the one in use is unchanged"
  fi
  rm -rf "$ctx"
  mkdir -p "$SETTINGS"
  if [ -f "$SETTINGS/image" ] && [ "$(head -1 "$SETTINGS/image")" != "$img" ]; then
    cp "$SETTINGS/image" "$SETTINGS/image.previous"
  fi
  echo "$img" > "$SETTINGS/image"
  ok "image $img built and in use (the one before it: sudo scripts/vm.sh rollback)"
}

cmd_rollback() {
  need_root; need_docker
  [ -f "$SETTINGS/image.previous" ] || die "no earlier image to go back to"
  local now before
  now="$(head -1 "$SETTINGS/image")"; before="$(head -1 "$SETTINGS/image.previous")"
  docker image inspect "$before" >/dev/null 2>&1 || die "the earlier image $before is gone"
  echo "$before" > "$SETTINGS/image"
  echo "$now" > "$SETTINGS/image.previous"
  ok "back to $before (rollback again returns to $now)"
}

write_units() {
  local minutes="$1"
  sed -e "s|@APP@|$REPO|g" -e "s|@TOP@|$TOP|g" "$REPO/vm/$UNIT.service" > "$UNIT_DIR/$UNIT.service" \
    && sed -e "s|@EVERY@|$minutes|g" "$REPO/vm/$UNIT.timer" > "$UNIT_DIR/$UNIT.timer" \
    || die "could not write the units into $UNIT_DIR"
}

cmd_schedule() {
  need_root
  local minutes="${1:-$EVERY}"
  case "$minutes" in ''|*[!0-9]*) die "minutes must be a number: sudo scripts/vm.sh schedule 60" ;; esac
  [ "$minutes" -ge 15 ] || die "at least 15 minutes between runs"
  write_units "$minutes"
  systemctl daemon-reload && systemctl enable --now "$UNIT.timer" >/dev/null \
    || die "systemd did not take the timer (systemctl status $UNIT.timer)"
  ok "a run every $minutes minutes, counted from the end of the one before; never two at once"
  echo "  Stop it: sudo scripts/vm.sh unschedule. See it: sudo scripts/vm.sh status"
}

cmd_unschedule() {
  need_root
  systemctl disable --now "$UNIT.timer" >/dev/null 2>&1 || true
  rm -f "$UNIT_DIR/$UNIT.timer" "$UNIT_DIR/$UNIT.service"
  systemctl daemon-reload 2>/dev/null || true
  ok "no more scheduled runs (a run going now finishes)"
}

cmd_status() {
  systemctl list-timers "$UNIT.timer" --no-pager 2>/dev/null | head -3
  systemctl status "$UNIT.service" --no-pager -n 0 2>/dev/null | head -5
  echo
  echo "Last lines of $SYSTEM/logs/pipeline.log:"
  tail -n 15 "$SYSTEM/logs/pipeline.log" 2>/dev/null || echo "  (no log yet)"
}

# -- install: every step checks first, so typing it again resumes -------------

install_docker() {
  if command -v docker >/dev/null 2>&1 && docker buildx version >/dev/null 2>&1; then
    ok "Docker $(docker version -f '{{.Server.Version}}' 2>/dev/null) with buildx"
    return
  fi
  command -v apt-get >/dev/null 2>&1 || die "install Docker and its buildx plugin, then type the command again"
  echo "  Docker comes from Debian's own packages (docker.io, docker-buildx)."
  ask_yes_no "  Install them now?" Y || die "Docker is needed. Nothing else changed."
  apt-get update -q && apt-get install -y -q docker.io docker-buildx git \
    || die "apt-get could not install Docker"
  systemctl enable --now docker >/dev/null 2>&1 || true
  docker buildx version >/dev/null 2>&1 || die "Docker's buildx plugin does not start"
  ok "Docker installed"
}

ensure_swap() {
  local have want="${SWAP%g}"
  have="$(swap_gb)"
  if [ "$have" -ge "$want" ]; then
    ok "${have} GB swap"
    return
  fi
  echo "  The VM has ${have} GB swap. Loading Whisper in float32 briefly needs about"
  echo "  4 GB more memory than it keeps; with ${want} GB swap that moment goes to"
  echo "  disk instead of the run being stopped (a ${want} GB file, $SWAP_FILE)."
  if [ -e "$SWAP_FILE" ]; then
    warn "$SWAP_FILE exists already and is not in use: left alone. Runs may be stopped while Whisper loads."
    return
  fi
  if ! ask_yes_no "  Create it now?" Y; then
    warn "no swap: runs may be stopped while Whisper loads (then: SWAP in vm.conf, and swap)"
    return
  fi
  local free
  free=$(( $(df -Pk / | awk 'NR==2 {print $4}') / 1048576 ))
  [ "$free" -gt $(( want + 5 )) ] || die "only ${free} GB free on /: not enough for a ${want} GB swap file"
  { fallocate -l "${want}G" "$SWAP_FILE" || dd if=/dev/zero of="$SWAP_FILE" bs=1M count=$(( want * 1024 )); } \
    && chmod 600 "$SWAP_FILE" && mkswap "$SWAP_FILE" >/dev/null && swapon "$SWAP_FILE" \
    || die "could not create the swap file $SWAP_FILE"
  grep -qs "^$SWAP_FILE " /etc/fstab || echo "$SWAP_FILE none swap sw 0 0" >> /etc/fstab
  ok "${want} GB swap ($SWAP_FILE, kept after a restart)"
}

make_folders() {
  mkdir -p "$SYSTEM" "$SETTINGS/config" || die "could not create $TOP"
  chown -R "$UID_GID" "$SYSTEM" "$SETTINGS" && chmod 750 "$SYSTEM" && chmod 700 "$SETTINGS" \
    || die "could not give $TOP to the pipeline's user"
  if [ ! -f "$SETTINGS/vm.conf" ]; then
    cat > "$SETTINGS/vm.conf" <<EOF
# audio-to-insight on this VM (scripts/vm.sh reads it; shell syntax).
# The container's memory limit: the VM's memory minus 2 GB, and the swap it
# may use beyond that (Whisper's loading needs it on a 16 GB VM). A run that
# would need more is stopped by Docker, not the VM.
MEMORY=$(default_memory)g
SWAP=8g
# Minutes from the end of one run to the start of the next (the timer).
EVERY=60
# Docker's network. "host" only if the proxy runs on this VM itself.
NETWORK=bridge
# If the VM reaches the internet through a proxy:
# HTTPS_PROXY=http://proxy.example.org:3128
# HTTP_PROXY=http://proxy.example.org:3128
# NO_PROXY=localhost,127.0.0.1
EOF
    chown "$UID_GID" "$SETTINGS/vm.conf"
  fi
  ok "folders: $SYSTEM (data), $SETTINGS (settings)"
}

cmd_install() {
  need_root
  bold "audio-to-insight on this VM"
  echo
  bold "1. The machine"
  [ "$(uname -s)" = Linux ] || die "this is for the Linux VM; on a Mac: bash install.sh"
  [ "$(uname -m)" = x86_64 ] || die "the image is built for x86_64 (this is $(uname -m))"
  if grep -qs '^ID=debian' /etc/os-release; then
    ok "$(sed -n 's/^PRETTY_NAME="\(.*\)"/\1/p' /etc/os-release)"
  else
    warn "not Debian: Docker runs the same image, but this script was written for Debian"
  fi
  local gb free
  gb=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 ))
  if [ "$gb" -ge 15 ]; then ok "${gb} GB memory"; else warn "${gb} GB memory: a run peaks at about 12 GB"; fi
  mkdir -p "$TOP" || die "could not create $TOP"
  free=$(( $(df -Pk "$TOP" | awk 'NR==2 {print $4}') / 1048576 ))
  if [ "$free" -ge 40 ]; then ok "${free} GB free at $TOP"; else warn "${free} GB free at $TOP: the image and models take about 25 GB"; fi
  ensure_swap
  echo
  bold "2. Docker"
  install_docker
  echo
  bold "3. Folders"
  make_folders
  load_conf
  echo
  bold "4. The image"
  local want
  want="audio-to-insight:$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
  if [ "$(head -1 "$SETTINGS/image" 2>/dev/null)" = "$want" ] && docker image inspect "$want" >/dev/null 2>&1; then
    ok "image $want present"
  else
    cmd_build
  fi
  echo
  bold "5. Logins"
  if [ -f "$SETTINGS/.env" ]; then
    ok "settings present (sudo scripts/vm.sh setup changes them)"
  else
    ( run_tool rw setup ) || die "setup did not finish. Type the command again to go on."
  fi
  echo
  bold "6. Speech test (downloads the English and German models once)"
  ( run_tool ro warmup ) || die "the speech test failed (see above). Type the command again to go on."
  echo
  bold "7. Check and schedule"
  ( run_tool ro doctor ) || die "the doctor found a problem (see above). Fix it, then type the command again."
  if [ -f "$UNIT_DIR/$UNIT.timer" ]; then
    ok "runs are scheduled (sudo scripts/vm.sh status)"
  elif ask_yes_no "  Run the pipeline every $EVERY minutes from now on?" Y; then
    cmd_schedule "$EVERY"
  else
    echo "  Not scheduled. Later: sudo scripts/vm.sh schedule"
  fi
  echo
  bold "Done. A project: sudo scripts/vm.sh new-project \"Name\"; what would run: sudo scripts/vm.sh dry-run"
}

# A command in the container, from a step of install (no exec: install goes on).
run_tool() {
  local mode="$1"; shift
  local img
  img="$(image)" || return 1
  fix_owner
  container_args "$mode" "$img"
  docker run "${ARGS[@]}" "$img" "$@"
}

cmd_update() {
  need_root; need_docker
  local before
  before="$(git -C "$REPO" rev-parse HEAD)"
  git -C "$REPO" pull --ff-only || die "git pull failed (local changes? git -C $REPO status)"
  if [ "$(git -C "$REPO" rev-parse HEAD)" = "$before" ] && [ -f "$SETTINGS/image" ]; then
    ok "already the latest version"
  else
    git -C "$REPO" log --no-merges --format='    %s' "$before..HEAD" | head -20
    cmd_build
  fi
  # Itself skips unless the engines or models changed (state/speech-test.json).
  ( run_tool ro warmup ) || warn "the speech test failed: sudo scripts/vm.sh warmup, after fixing what it says"
  ( run_tool ro doctor ) || true
}

CMD="${1:-}"
[ $# -gt 0 ] && shift
load_conf
case "$CMD" in
  install) cmd_install ;;
  update) cmd_update ;;
  build) cmd_build ;;
  rollback) cmd_rollback ;;
  setup) need_root; need_docker; [ -t 0 ] || die "setup asks questions: run it in a terminal"
         mkdir -p "$SETTINGS/config"; in_container rw setup ;;
  service) need_root; need_docker; [ -t 0 ] || die "service asks a question: run it in a terminal"
         in_container rw service ;;
  doctor|dry-run|run|translate|code|demo|warmup|bench|wer|new-project|forget-project|services|models|shell)
    need_root; need_docker; in_container ro "$CMD" "$@" ;;
  schedule) cmd_schedule "$@" ;;
  unschedule) cmd_unschedule ;;
  status) cmd_status ;;
  logs) exec tail -n 50 -f "$SYSTEM/logs/pipeline.log" ;;
  *) sed -n '3,25p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac

#!/usr/bin/env bash
# =============================================================================
#  Runs on a schedule (owner's decision, 2026-10-26): a launchd agent starts
#  the pipeline every hour (the default), the run does what is waiting and
#  exits. Nothing keeps running in between.
#
#    scripts/schedule.sh install [MINUTES]   make schedule [EVERY=60]
#    scripts/schedule.sh remove              make unschedule
#    scripts/schedule.sh status              make schedule-status
#    scripts/schedule.sh run                 what launchd starts
#    scripts/schedule.sh plist MINUTES       print the agent (tests)
#
#  launchd never starts a second copy of the job while one is running, and
#  the pipeline's run lock keeps a hand-started run apart too. An hour missed
#  while the Mac slept runs once when it wakes. On battery, a scheduled run
#  is skipped (a long transcription would drain it) unless installed with
#  BATTERY=1. Runs bash 3.2 (macOS's own) and newer.
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/paths.sh
. "$REPO/scripts/paths.sh"
LABEL="de.dkfz.audio-to-insight"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME_DIR/logs/schedule.log"
LOG_MAX_BYTES=5000000

ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }
die()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; exit 1; }

xml() {  # the few characters XML does not take as they are
  printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'
}

plist() {
  local minutes="$1" battery="${2:-0}"
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$(xml "$REPO/scripts/schedule.sh")</string>
    <string>run</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$(xml "$REPO")</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>AUDIO_TO_INSIGHT_HOME</key>
    <string>$(xml "$HOME_DIR")</string>
    <key>A2I_ALLOW_BATTERY</key>
    <string>$battery</string>
  </dict>
  <key>StartInterval</key>
  <integer>$((minutes * 60))</integer>
  <key>RunAtLoad</key>
  <false/>
  <key>ProcessType</key>
  <string>Background</string>
  <key>StandardOutPath</key>
  <string>$(xml "$LOG")</string>
  <key>StandardErrorPath</key>
  <string>$(xml "$LOG")</string>
</dict>
</plist>
EOF
}

# The folders macOS protects from background jobs: a launchd job may not
# read the code there without Full Disk Access for /bin/bash.
protected_code_folder() {
  case "$REPO/" in
    "$HOME/Documents/"*|"$HOME/Desktop/"*|"$HOME/Downloads/"*|"$HOME/Library/Mobile Documents/"*) return 0 ;;
  esac
  return 1
}

full_disk_access_help() {
  warn "The code is in $(dirname "$REPO"), which macOS protects from background"
  warn "jobs. Simplest: put it in its place ($A2I_APP), then schedule again:"
  warn "  make unschedule && bash \"$REPO/install.sh\""
  warn "  (the installer moves it there and offers the hourly runs at the end)"
  warn "Or, if you have not done so yet, allow bash once: System Settings,"
  warn "Privacy & Security, Full Disk Access, '+', Cmd+Shift+G, /bin/bash, Open."
  warn "If neither is done, scheduled runs stop with 'Operation not permitted'"
  warn "(make schedule-status shows it)."
}

minutes_ok() {
  case "$1" in ''|*[!0-9]*) return 1 ;; esac
  [ "$1" -ge 15 ] && [ "$1" -le 1440 ]
}

install() {
  local minutes="${1:-60}" battery="${BATTERY:-0}"
  minutes_ok "$minutes" || die "EVERY must be a number of minutes from 15 to 1440 (got: $minutes)"
  [ "$(uname -s)" = "Darwin" ] || die "make schedule is for macOS (launchd); the Linux VM uses a systemd timer"
  [ -x "$HOME_DIR/venv/bin/python" ] || die "the pipeline is not installed yet: type bash install.sh"
  [ -f "$REPO/.env" ] || die ".env missing: type make setup"
  # A scheduled run cannot ask for anything: the token, or the pack, first.
  if ! [ -f "$HOME_DIR/models/pyannote/speaker-diarization-community-1/PACK.json" ] \
      && ! grep -Eq '^HF_TOKEN=hf_[A-Za-z0-9]{20,}' "$REPO/.env"; then
    die "no Hugging Face token in .env and no speaker model pack: type make run once by hand first"
  fi
  mkdir -p "$HOME/Library/LaunchAgents" "$HOME_DIR/logs" || die "could not create the folders"
  plist "$minutes" "$battery" > "$PLIST.tmp" && mv "$PLIST.tmp" "$PLIST" \
    || die "could not write $PLIST"
  plutil -lint "$PLIST" >/dev/null 2>&1 || die "the agent file is not valid: $PLIST"
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$PLIST" || die "launchctl refused the agent ($PLIST)"
  ok "runs every $minutes minutes, while you are logged in (log: $LOG)"
  if [ "$battery" = 1 ]; then
    ok "also on battery"
  else
    ok "skipped while on battery (BATTERY=1 to allow)"
  fi
  if protected_code_folder; then full_disk_access_help; fi
  echo "  Stop: make unschedule. Last runs: make schedule-status."
}

remove() {
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  if [ -f "$PLIST" ]; then
    rm -f "$PLIST"
    ok "scheduled runs stopped (a run going now finishes)"
  else
    ok "no scheduled runs were set up"
  fi
}

status() {
  if [ ! -f "$PLIST" ]; then
    echo "No scheduled runs (make schedule sets them up)."
    return 0
  fi
  local seconds
  seconds="$(sed -n '/StartInterval/{n;s/[^0-9]//gp;}' "$PLIST")"
  echo "Scheduled: every $((${seconds:-3600} / 60)) minutes ($PLIST)"
  launchctl print "gui/$(id -u)/$LABEL" 2>/dev/null \
    | grep -E 'state =|last exit code|runs =' | sed 's/^[[:space:]]*/  /'
  if [ -f "$LOG" ]; then
    if grep -q "Operation not permitted" "$LOG" 2>/dev/null; then
      full_disk_access_help
    fi
    echo "Last lines of $LOG:"
    tail -n 15 "$LOG" | sed 's/^/  /'
  fi
}

on_battery() {
  command -v pmset >/dev/null 2>&1 || return 1
  pmset -g batt 2>/dev/null | head -1 | grep -q "Battery Power"
}

rotate_log() {
  [ -f "$LOG" ] || return 0
  local size
  size="$(wc -c < "$LOG" | tr -d ' ')"
  if [ "${size:-0}" -gt "$LOG_MAX_BYTES" ]; then
    mv -f "$LOG" "$LOG.1"
  fi
}

run() {
  rotate_log
  echo "=== $(date '+%Y-%m-%d %H:%M') scheduled run"
  if [ "${A2I_ALLOW_BATTERY:-0}" != 1 ] && on_battery; then
    echo "On battery: skipped. The next scheduled run tries again."
    return 0
  fi
  cd "$REPO" || { echo "Operation not permitted or missing: $REPO"; return 1; }
  bash "$REPO/scripts/native.sh" run
}

case "${1:-}" in
  install) install "${2:-}" ;;
  remove) remove ;;
  status) status ;;
  run) run ;;
  plist) plist "${2:-60}" "${3:-0}" ;;
  *) echo "Usage: scripts/schedule.sh install [MINUTES] | remove | status | run"; exit 1 ;;
esac

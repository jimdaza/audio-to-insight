#!/usr/bin/env bash
# =============================================================================
#  Once, on a Mac set up before 2026-10-26: move the pipeline's own files
#  from ~/audio-to-insight/ into ~/audio-to-insight/system/ (scripts/paths.sh).
#  Called by scripts/native.sh setup (bash install.sh, make update).
#
#  Moved: models, timing data and run history (state), logs, working files
#  (staging, with any transcript waiting to upload), caches, rclone, and the
#  try-out results (experiments). Nothing is downloaded again.
#  Rebuilt, not moved: the Python environments and uv's Python. They remember
#  the folder they were built in, so moved they would not start; setup builds
#  them again right after this (20 to 40 minutes, once). Only folders that
#  are recognisably such environments are removed.
#  Never touched: app/ and workspace/ (they belong where they are) and
#  anything else found there, which is only named.
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/paths.sh
. "$REPO/scripts/paths.sh"

ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }
die()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; exit 1; }

OLD="$A2I_TOP"
NEW="$HOME_DIR"
MOVE="models state logs staging cache bin experiments"
REBUILD="venv venv-lid venv-whispermlx venv-omnilingual venv-analysis python"

# Only for the standard place, and only when an old layout is there.
[ "$NEW" = "$OLD/system" ] || exit 0
found=""
for d in $MOVE $REBUILD; do
  [ -e "$OLD/$d" ] && found=1
done
[ -n "$found" ] || exit 0

if pgrep -f "audio_to_insight --once" >/dev/null 2>&1; then
  die "a run is going on this Mac; let it finish (or stop it), then try again"
fi

echo "  Tidying $OLD: the pipeline's own files move into system/ (once)."
mkdir -p "$NEW" || die "could not create $NEW"
for d in $MOVE; do
  [ -e "$OLD/$d" ] || continue
  if [ -e "$NEW/$d" ] && [ -n "$(ls -A "$NEW/$d" 2>/dev/null)" ]; then
    warn "$NEW/$d already has files: $OLD/$d left where it is"
    continue
  fi
  rmdir "$NEW/$d" 2>/dev/null
  mv "$OLD/$d" "$NEW/$d" || die "could not move $OLD/$d"
  ok "moved $d"
done

# Try-out environments inside experiments/ remember their folder too.
if [ -d "$NEW/experiments" ]; then
  for cfg in "$NEW"/experiments/*/pyvenv.cfg "$NEW"/experiments/*/*/pyvenv.cfg; do
    [ -f "$cfg" ] || continue
    rm -rf "$(dirname "$cfg")" && ok "removed a try-out environment (made again when used)"
  done
fi

for d in $REBUILD; do
  path="$OLD/$d"
  [ -e "$path" ] || continue
  # A Python environment (pyvenv.cfg), or uv's Python folder (cpython-*).
  if [ -f "$path/pyvenv.cfg" ] || ls -d "$path"/cpython-* >/dev/null 2>&1; then
    rm -rf "$path" && ok "removed $d (built again now)"
  else
    warn "$path does not look like a Python environment: left alone"
  fi
done

left=""
for entry in "$OLD"/* "$OLD"/.[!.]*; do
  [ -e "$entry" ] || continue
  case "$(basename "$entry")" in
    app|app-previous-*|workspace|system|README.txt|audio-to-insight.command|.DS_Store) ;;
    *) left="$left $(basename "$entry")" ;;
  esac
done
[ -z "$left" ] || warn "also in $OLD, not part of the layout (left alone):$left"
ok "layout tidied: $NEW"

#!/usr/bin/env bash
# =============================================================================
#  The menu (make menu, or double-click audio-to-insight.command in
#  ~/audio-to-insight): the everyday commands by number, for people who do
#  not want to type make commands (owner, 2026-10-31: foolproof for the
#  user).
#
#  It only calls the same make commands the guides describe, so the menu
#  and the docs never differ. A file or folder is asked for by dragging it
#  from Finder into the Terminal window. Everything else (comparisons,
#  evaluations, the lab) stays a make command: make help lists them.
# =============================================================================

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
# shellcheck source=scripts/ask.sh
. "./scripts/ask.sh"
# shellcheck source=scripts/paths.sh
. "./scripts/paths.sh"

bold() { printf '\033[1m%s\033[0m\n' "$1"; }

# A path typed or dragged in from Finder: Terminal writes it with \ before
# spaces, or in quotes, and a space at the end.
clean_path() {
  local p="$1"
  p="${p#"${p%%[![:space:]]*}"}"   # leading space
  p="${p%"${p##*[![:space:]]}"}"   # trailing space
  case "$p" in
    \'*\') p="${p:1:${#p}-2}" ;;
    \"*\") p="${p:1:${#p}-2}" ;;
    *) p="$(printf '%s' "$p" | sed 's/\\\(.\)/\1/g')" ;;
  esac
  # shellcheck disable=SC2088 # a literal "~/" typed by the user
  case "$p" in "~/"*) p="$HOME/${p:2}" ;; esac
  printf '%s' "$p"
}

# ask_path QUESTION KIND(file|folder): sets PICKED, three tries.
ask_path() {
  local reply
  PICKED=""
  for _ in 1 2 3; do
    read -r -p "$1 " reply || return 1
    [ -n "$reply" ] || { echo "  Nothing chosen."; return 1; }
    reply="$(clean_path "$reply")"
    if [ "$2" = file ] && [ -f "$reply" ]; then PICKED="$reply"; return 0; fi
    if [ "$2" = folder ] && [ -d "$reply" ]; then PICKED="$reply"; return 0; fi
    echo "  Not a $2 on this Mac: $reply"
    echo "  (Drag it from Finder into this window, then press Return.)"
  done
  return 1
}

# do_make TARGET [VAR=value ...]: the command shown, then run.
do_make() {
  echo
  echo "  > make $*"
  echo
  if make --no-print-directory "$@"; then
    echo
    bold "  Done."
  else
    echo
    bold "  It stopped: the lines above say why and what to do."
  fi
}

pause() {
  echo
  read -r -p "  Press Return for the menu. " _ || exit 0
}

translate_one() {
  echo
  echo "  A reviewed file is one renamed ..._CORRECTED.docx."
  ask_path "  Drag the _CORRECTED.docx file here, then press Return:" file || return
  case "$(printf '%s' "$PICKED" | tr '[:upper:]' '[:lower:]')" in
    *corrected*.docx) do_make translate-file FILE="$PICKED" ;;
    *) echo "  Only a reviewed file is translated: its name must end in _CORRECTED.docx." ;;
  esac
}

translate_folder() {
  echo
  ask_path "  Drag the folder with the _CORRECTED.docx files here, then press Return:" folder \
    || return
  do_make translate-folder DIR="$PICKED"
}

new_project() {
  local name
  echo
  echo "  A new, empty project with every folder in place; you then copy the"
  echo "  recordings into its Recordings folder."
  read -r -p "  Name of the project (Return cancels): " name || return
  [ -n "$name" ] || { echo "  Cancelled."; return; }
  do_make new-project NAME="$name"
}

schedule() {
  echo
  make --no-print-directory schedule-status
  echo
  if ask_yes_no "  Run automatically every hour (only on power, never on battery)?" Y; then
    do_make schedule
  elif ask_yes_no "  Stop the automatic runs?" N; then
    do_make unschedule
  fi
}

show_log() {
  local log="$HOME_DIR/logs/pipeline.log"
  echo
  if [ -f "$log" ]; then
    tail -n 40 "$log"
    echo
    echo "  (The last 40 lines of $log)"
  else
    echo "  No log yet: nothing has run on this Mac."
  fi
}

menu() {
  echo
  bold "audio-to-insight"
  echo "   1  Process what is waiting now (transcribe, translate, AI coding)"
  echo "   2  Show what a run would do (changes nothing)"
  echo "   3  Translate one reviewed file"
  echo "   4  Translate a folder of reviewed files"
  echo "   5  Try everything on two public readings (no interview data)"
  echo "   6  Check this computer"
  echo "   7  Automatic runs (every hour)"
  echo "   8  Create a new project"
  echo "   9  Get the latest version"
  echo "  10  Show the end of the log"
  echo "  11  The models this computer's service offers"
  echo "  12  Change the translation and coding service"
  echo "   q  Quit"
  echo "  (Everything else: make help, in this folder.)"
}

while true; do
  menu
  read -r -p "  Choose a number: " choice || { echo; exit 0; }
  case "$choice" in
    1) do_make run ;;
    2) do_make dry-run ;;
    3) translate_one ;;
    4) translate_folder ;;
    5) do_make demo ;;
    6) do_make doctor ;;
    7) schedule ;;
    8) new_project ;;
    9) do_make update ;;
    10) show_log ;;
    11) do_make models ;;
    12) do_make service ;;
    q|Q|quit|exit) exit 0 ;;
    "") continue ;;
    *) echo "  Type a number from the list, or q to quit."; continue ;;
  esac
  pause
done

#!/usr/bin/env bash
# =============================================================================
#  One-command install, on a Mac (Apple Silicon). The pipeline runs directly
#  on macOS in a pinned Python environment (scripts/native.sh); there is no
#  Docker.
#
#  Usage:  bash install.sh
#
#  One straight path (owner's request, 2026-10-16: the first colleague
#  install jumped between documents and failed on permissions). First what
#  to have ready, asked before anything happens, and the program moved to
#  ~/audio-to-insight/app; then seven numbered steps:
#    1. this Mac: macOS, Apple Silicon, memory, disk
#    2. Homebrew and the tools from it, with the permission problems that
#       stopped the first colleague install explained (Homebrew owned by
#       another account; no administrator rights)
#    3. accounts: Hugging Face token (none with the model pack), where the
#       projects live, the translation and coding service (setup.sh)
#    4. the Python environments (scripts/native.sh setup), 20 to 40 minutes
#    5. the speech test: English and German through every step once
#    6. the first project
#    7. the full check (make doctor), and the offer to run every hour
#
#  Safe to run again at any point: it skips what is done.
# =============================================================================

set -uo pipefail

bold() { printf '\n\033[1m%s\033[0m\n' "$1"; }
ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }
die()  { printf '  \033[31mSTOP\033[0m  %s\n' "$1"; shift; for l in "$@"; do printf '        %s\n' "$l"; done
         printf '\n  Nothing is lost: fix the above, then run  bash install.sh  again.\n'; exit 1; }

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# No usage reports from any tool or library (docs/EGRESS-AUDIT.md).
# shellcheck source=scripts/privacy_env.sh
. "$REPO_DIR/scripts/privacy_env.sh"
# shellcheck source=scripts/ask.sh
. "$REPO_DIR/scripts/ask.sh"
ME="${USER:-$(id -un)}"
# shellcheck source=scripts/paths.sh
. "$REPO_DIR/scripts/paths.sh"
STEPS=7
step() { bold "Step $1 of $STEPS: $2"; }

# The tools the pipeline needs from Homebrew (scripts/native.sh installs any
# that are missing).
BREW_TOOLS="uv ffmpeg libsndfile"

# -- 1. what to have ready ---------------------------------------------------

checklist() {
  bold "audio-to-insight install"
  echo "  About an hour, mostly waiting. Have ready:"
  echo "    - the power cable and internet (for Nextcloud: its network or VPN, if it needs one)"
  echo "    - at DKFZ: a network other than Dienst (it blocks downloads), e.g. eduroam"
  echo "    - this Mac's password (an administrator's, if Homebrew is missing)"
  if [ ! -d "$REPO_DIR/model-pack" ]; then
    echo "    - a Hugging Face read token (docs/INSTALL.md, \"Before you start\")"
  fi
  if [ -t 0 ]; then
    ask_yes_no "  Start now?" Y \
      || { echo "  Nothing changed. Type  bash install.sh  when ready."; exit 0; }
  fi
}

# -- 2. this Mac -------------------------------------------------------------

check_mac() {
  step 1 "This Mac"
  [ "$(uname -s)" = "Darwin" ] || die "audio-to-insight runs on macOS only; this is $(uname -s)."
  ok "macOS $(sw_vers -productVersion 2>/dev/null || echo '?')"
  # Apple Silicon only (owner, 2026-10-31: M1 or later): the pinned
  # packages have no Intel Mac build (torch 2.8), and the GPU engines and a
  # local model need the Apple GPU.
  [ "$(uname -m)" = "arm64" ] \
    || die "This Mac has an Intel processor: audio-to-insight needs a Mac with Apple Silicon (M1 or later)."
  ok "Apple Silicon"
  local mem_gb free_gb
  mem_gb=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
  if [ "$mem_gb" -ge 16 ]; then ok "${mem_gb} GB memory"
  else warn "${mem_gb} GB memory: 16 GB or more is recommended; close other apps while it runs"; fi
  free_gb=$(( $(df -Pk "$HOME" 2>/dev/null | awk 'NR==2 {print $4}') / 1048576 ))
  if [ "$free_gb" -ge 40 ]; then ok "${free_gb} GB free disk"
  else
    die "Only ${free_gb} GB free disk; the programs and speech models need about 40 GB." \
      "Free some space (Apple menu, System Settings, General, Storage)."
  fi
  case "$REPO_DIR/" in
    "$HOME_DIR/"*) die "The program is inside $HOME_DIR, the folder the installer builds." \
      "Move it out (to Downloads, say) and run its installer from there:" \
      "  mv \"$REPO_DIR\" ~/Downloads/ && bash ~/Downloads/$(basename "$REPO_DIR")/install.sh" ;;
  esac
  if [ ! -w "$REPO_DIR" ]; then
    die "No write permission in the code folder $REPO_DIR." \
      "It must belong to your user account. Copy it to your own Downloads" \
      "folder and run its installer from there (it then puts itself in place):" \
      "  cp -R \"$REPO_DIR\" ~/Downloads/ && bash ~/Downloads/$(basename "$REPO_DIR")/install.sh"
  fi
  if [ -e "$HOME_DIR" ] && [ ! -w "$HOME_DIR" ]; then
    die "No write permission in $HOME_DIR (it belongs to another account)." \
      "Ask the Mac's administrator to give it to you:" \
      "  sudo chown -R \"$ME\" \"$HOME_DIR\""
  fi
  ok "program: $REPO_DIR"
}

# The program belongs in ~/audio-to-insight/app (scripts/paths.sh; owner,
# 2026-10-26). Unzipped anywhere (Downloads, the Desktop), it moves itself
# there and starts again from there. A version already installed there is
# replaced only when the person agrees: its settings (.env, config/, the
# model pack) are carried over, and it is kept beside as app-previous-...
place_program() {
  local here there old reply f
  here="$(cd "$REPO_DIR" && pwd -P)"
  there="$(cd "$A2I_APP" 2>/dev/null && pwd -P)"
  [ "$here" = "$there" ] && return 0
  case "$A2I_APP/" in
    "$here/"*) die "The program folder would end up inside itself." \
      "Move it out of $A2I_TOP first, then run bash install.sh again." ;;
  esac
  mkdir -p "$A2I_TOP" || die "Cannot create $A2I_TOP." "It must be in your own home folder."
  if [ -e "$A2I_APP" ]; then
    bold "  The program is already installed in $A2I_APP."
    ask_yes_no "  Replace it with this version, keeping its settings?" Y \
      || die "Nothing changed." "To work with the installed one: cd $A2I_APP"
    old="$A2I_TOP/app-previous-$(date +%Y%m%d-%H%M%S)"
    mv "$A2I_APP" "$old" || die "Could not set the installed version aside."
    for f in .env config/config.yaml config/rclone.conf; do
      if [ -f "$old/$f" ] && [ ! -e "$REPO_DIR/$f" ]; then
        mkdir -p "$(dirname "$REPO_DIR/$f")" \
          && cp -p "$old/$f" "$REPO_DIR/$f" || die "Could not copy $f from $old."
      fi
    done
    if [ -d "$old/model-pack" ] && [ ! -e "$REPO_DIR/model-pack" ]; then
      cp -R "$old/model-pack" "$REPO_DIR/" || die "Could not copy the model pack."
    fi
    ok "settings carried over; the previous version is in $old (delete it once this one works)"
  fi
  mv "$REPO_DIR" "$A2I_APP" || die "Could not move the program to $A2I_APP."
  ok "program moved to $A2I_APP"
  cd "$A2I_APP" || die "Cannot open $A2I_APP."
  A2I_PLACED=1 exec bash "$A2I_APP/install.sh"
}

# -- 3. Homebrew -------------------------------------------------------------

is_admin() { id -Gn 2>/dev/null | tr ' ' '\n' | grep -qx admin; }

# Homebrew's own path lines, once, in ~/.zprofile, so Terminal finds brew
# (and ffmpeg) in every new window: the step people missed after
# Homebrew's installer printed "Next steps".
brew_on_path() {
  local brew
  for brew in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [ -x "$brew" ]; then
      eval "$("$brew" shellenv)"
      case ":$PATH:" in *":${brew%/brew}:"*) ;; *) PATH="${brew%/brew}:$PATH" ;; esac
      if ! grep -qs "$brew shellenv" "$HOME/.zprofile"; then
        printf '\n# Homebrew (added by audio-to-insight install)\neval "$(%s shellenv)"\n' "$brew" >> "$HOME/.zprofile"
        ok "Homebrew added to ~/.zprofile (found in every new Terminal window)"
      fi
      return 0
    fi
  done
  return 1
}

missing_tools() {
  local tool missing=""
  for tool in $BREW_TOOLS; do
    if [ "$tool" = libsndfile ]; then
      brew list --versions libsndfile >/dev/null 2>&1 || missing="$missing $tool"
    else
      command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
    fi
  done
  echo "${missing# }"
}

check_homebrew() {
  step 2 "Homebrew and the tools from it"
  if ! brew_on_path; then
    is_admin || die "Homebrew is not installed, and installing it needs an administrator account." \
      "This account ($ME) is not one. Either log in once as an administrator and run" \
      "  bash install.sh  there (Homebrew is then installed for the Mac), or ask IT to" \
      "install Homebrew (https://brew.sh) and then:  brew install $BREW_TOOLS"
    echo "  Installing Homebrew (it also installs Apple's command line tools)."
    echo "  It asks for this Mac's password (nothing appears while typing) and to press"
    echo "  Return. This takes 5 to 15 minutes."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" \
      || die "The Homebrew installer stopped (see its message above)."
    brew_on_path || die "Homebrew was installed but cannot be found. Close Terminal, open it again, run  bash install.sh"
  fi
  ok "Homebrew $(brew --version 2>/dev/null | head -1 | awk '{print $2}')"

  # make and git come with Apple's command line tools.
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "  Apple's command line tools are missing. A window opens: click Install."
    xcode-select --install >/dev/null 2>&1
    local waited=0
    until xcode-select -p >/dev/null 2>&1; do
      [ "$waited" -ge 1800 ] && die "The command line tools did not finish installing within 30 minutes."
      sleep 10; waited=$((waited + 10))
    done
  fi
  ok "Apple command line tools"

  local missing
  missing="$(missing_tools)"
  if [ -n "$missing" ] && [ ! -w "$(brew --prefix)" ]; then
    # The "no write permission" of the first colleague install: Homebrew
    # was set up by another account on this Mac.
    die "Homebrew on this Mac belongs to another user account ($(stat -f %Su "$(brew --prefix)" 2>/dev/null || echo '?')), so it cannot install for you" \
      "(\"no write permission\"). That person, or IT, runs once in Terminal:" \
      "  brew install $missing" \
      "Then come back to this account and run  bash install.sh  again."
  fi
  if [ -n "$missing" ]; then
    echo "  Installing with Homebrew: $missing"
    # shellcheck disable=SC2086
    brew install -q $missing || die "brew install $missing failed (see the message above)."
  fi
  ok "uv, ffmpeg, libsndfile"
}

# -- 4. accounts -------------------------------------------------------------

accounts() {
  step 3 "Accounts: where the projects live, and the translation service"
  if [ -d .git ] && command -v pre-commit >/dev/null 2>&1; then
    pre-commit install >/dev/null 2>&1 && ok "secret guard (pre-commit) installed"
  fi
  if [ -f .env ] && [ -f config/rclone.conf ]; then
    ok "already set up (.env and config/rclone.conf). To change them: make setup"
  else
    bash scripts/setup.sh || die "Setup did not finish (see above). Nothing was saved."
  fi
}

# -- 5, 6 --------------------------------------------------------------------

environment() {
  step 4 "Speech engines and Python (20 to 40 minutes the first time)"
  bash scripts/native.sh setup || die "Building the Python environment stopped (see the message above)."
}

# The speech test (owner's decision, 2026-10-28): English and German through
# every step once, so their models are on the Mac before the first
# interview, and the whole chain is known to work. Once: it skips itself
# while nothing it depends on has changed (audio_to_insight.warmup).
speech_test() {
  step 5 "Speech test: English and German (downloads the speech models, 15 to 30 minutes the first time)"
  bash scripts/native.sh warmup \
    || die "The speech test stopped (see the message above)." \
           "A download failed? Connect to another network (at DKFZ: not Dienst) and run again."
}

first_project() {
  step 6 "First project"
  if [ -t 0 ]; then
    first_project_ask
  fi
  echo '  A project later:  make new-project NAME="Study name"'
}

# y/N, asked again until the answer is one of them (scripts/ask.sh): a name
# typed here used to count as "no", and nothing was created.
first_project_ask() {
  local name
  if ! ask_yes_no "  Create a project folder now?" N; then
    echo "  No project created now."
    return 0
  fi
  read -r -p "  Project name (e.g. Neighborhood Health Study): " name
  name="$(printf '%s' "$name" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
  if [ -n "$name" ]; then
    make --no-print-directory new-project NAME="$name" || warn "not created; see above"
  else
    echo "  No project created now."
  fi
}

final_check() {
  step 7 "Check"
  if bash scripts/doctor.sh; then
    bold "Installed."
    offer_schedule
  else
    bold "Installed, but the check above found a problem (FAIL): it says what to do."
  fi
  cat <<'NEXT'
  Easiest: double-click audio-to-insight.command in ~/audio-to-insight
  (or type: make menu). The everyday commands by number.
  Or in Terminal, inside this folder:
    make dry-run    shows what would happen; changes nothing
    make run        transcribes every new recording now
  Automatic runs:   make schedule (every hour), make unschedule
  New project:      make new-project NAME="Study name"
  Guide:            docs/INSTALL.md
NEXT
}

# Runs on a schedule (owner's decision, 2026-10-26): offered once, here.
offer_schedule() {
  echo
  if ask_yes_no "  Transcribe new recordings automatically, every hour?" Y; then
    bash scripts/schedule.sh install 60 || echo "  Not set up; later: make schedule"
  else
    echo "  Not now. Later: make schedule"
  fi
}

main() {
  cd "$REPO_DIR" || exit 1
  # setup.sh and native.sh leave the "what next" to the installer.
  export A2I_FROM_INSTALL=1
  if [ -z "${A2I_PLACED:-}" ]; then
    checklist
    place_program
  fi
  check_mac
  check_homebrew
  accounts
  environment
  speech_test
  first_project
  final_check
}

# Sourced by tests: functions only.
[ "${BASH_SOURCE[0]}" = "$0" ] && main "$@"

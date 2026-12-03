#!/usr/bin/env bash
# =============================================================================
#  Interactive first-run setup.
#
#  The rule this script follows: nothing is written to .env until every value
#  has been proven to work with a live call. A config file full of plausible
#  but wrong credentials is worse than no config file, because the failure
#  surfaces three hours into a transcription run instead of now.
# =============================================================================

set -uo pipefail

# Where the settings go: the code folder on a Mac; on the Linux VM the
# settings folder (scripts/container.sh sets A2I_SETTINGS and
# A2I_NEXTCLOUD_ONLY: the VM works on Nextcloud only).
SETTINGS="${A2I_SETTINGS:-.}"
ENV_FILE="$SETTINGS/.env"
# shellcheck source=scripts/paths.sh
. "scripts/paths.sh"
# shellcheck source=scripts/ask.sh
. "scripts/ask.sh"
# What to type to try again: inside bash install.sh, the installer itself.
AGAIN="${A2I_FROM_INSTALL:+bash install.sh}"
[ -n "${A2I_SETTINGS:-}" ] && AGAIN="sudo scripts/vm.sh setup"
AGAIN="${AGAIN:-make setup}"
CONFIG_FILE="$SETTINGS/config/config.yaml"
RCLONE_CONF="$SETTINGS/config/rclone.conf"
# What .env says about rclone.conf: relative to the code folder on a Mac.
if [ -n "${A2I_SETTINGS:-}" ]; then RCLONE_LINE="$RCLONE_CONF"; else RCLONE_LINE="./config/rclone.conf"; fi
mkdir -p "$SETTINGS/config" || { echo "Cannot create $SETTINGS/config."; exit 1; }

bold()  { printf '\033[1m%s\033[0m\n' "$1"; }
ok()    { printf '  \033[32mok\033[0m    %s\n' "$1"; }
fail()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; }
warn()  { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }

# --- Guard rails -------------------------------------------------------------

# The translation and coding service (scripts/service_choice.sh).
# shellcheck source=scripts/service_choice.sh
. "scripts/service_choice.sh"
load_services

# Settings this script does not ask about (NATIVE_THREADS, and any line
# added by hand) are carried over from an existing .env; so are the
# services' keys, unless a new one is given. Re-running setup once lost
# the key.
MANAGED="^(HF_TOKEN|NEXTCLOUD_URL|NEXTCLOUD_USER|NEXTCLOUD_APP_PASSWORD|PROJECTS_FOLDER|RCLONE_CONF|$SERVICE_VARIABLES)="
KEPT_LINES=""
if [ -f "$ENV_FILE" ]; then
  bold "A .env already exists."
  ask_yes_no "Replace its logins? (Other settings in it are kept.)" N \
    || { echo "Aborted. Nothing changed."; exit 0; }
  KEPT_LINES="$(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' "$ENV_FILE" | grep -vE "$MANAGED")"
  read_old_services "$ENV_FILE"
fi

# A copy made by `make bundle` has no git, so nothing can be committed.
if git rev-parse --git-dir >/dev/null 2>&1 && ! git check-ignore -q "$ENV_FILE" 2>/dev/null; then
  fail ".env is NOT gitignored. Refusing to continue."
  echo "  Fix .gitignore before storing any credential."
  exit 1
fi
ok ".env is kept out of git"

command -v curl >/dev/null || { fail "curl not found"; exit 1; }

# Collect into plain variables; write only at the end. No associative arrays:
# macOS ships bash 3.2, which does not support `declare -A`.

bold ""
bold "=============================================="
bold " audio-to-insight setup"
bold "=============================================="
echo "Each credential is tested before anything is saved."
echo

# --- 1. Hugging Face ---------------------------------------------------------
# Three tries per step: a typo should not mean starting over. Secrets go to
# curl on stdin, never on its command line, where `ps` would show them.

bold "1. Hugging Face token"
HF_TOKEN=""
PACK_HERE="model-pack/speaker-diarization-community-1/PACK.json"
PACK_DONE="$HOME_DIR/models/pyannote/speaker-diarization-community-1/PACK.json"
if [ -f "$PACK_HERE" ] || [ -f "$PACK_DONE" ]; then
  # The speaker model came with the code (make model-pack): no account.
  ok "speaker model pack found: no Hugging Face token needed"
else
echo "   Needed once, to download the speaker diarization model. Before this:"
echo "     a) log in at https://huggingface.co"
echo "     b) open https://hf.co/pyannote/speaker-diarization-community-1"
echo "        and accept its terms"
echo "     c) create a READ token at https://hf.co/settings/tokens"
echo
HF_TOKEN=""
for attempt in 1 2 3; do
  read -r -s -p "   Paste the token (hf_..., input hidden): " token; echo
  if [[ ! "$token" =~ ^hf_[A-Za-z0-9]{20,}$ ]]; then
    fail "That does not look like a Hugging Face token (it starts with hf_)."
    continue
  fi
  HF_RESPONSE=$(printf 'Authorization: Bearer %s\n' "$token" \
    | curl -fsS -H @- https://huggingface.co/api/whoami-v2 2>/dev/null)
  if [ -z "$HF_RESPONSE" ]; then
    fail "Hugging Face rejected this token. Copy it again from hf.co/settings/tokens."
    continue
  fi
  HF_TOKEN="$token"
  break
done
[ -n "$HF_TOKEN" ] || { fail "No working token after 3 tries. Nothing saved; type '$AGAIN' again."; exit 1; }
HF_USER=$(printf '%s' "$HF_RESPONSE" | python3 -c \
  'import json,sys; print(json.load(sys.stdin).get("name","?"))' 2>/dev/null)
ok "token accepted (Hugging Face user: $HF_USER)"

# The model *info* API answers 200 even without the terms accepted, so test
# what a run actually needs: one byte of a model file. 200/206/302 means
# access granted; 401/403 means the terms are not accepted.
code=$(printf 'Authorization: Bearer %s\n' "$HF_TOKEN" | curl -sS -o /dev/null -r 0-0 \
  -w '%{http_code}' -H @- \
  "https://huggingface.co/pyannote/speaker-diarization-community-1/resolve/main/config.yaml" \
  2>/dev/null)
case "$code" in
  200|206|302) ok "speaker diarization model: access granted" ;;
  *) warn "speaker diarization model: no access yet (HTTP $code)."
     warn "Accept its terms at https://hf.co/pyannote/speaker-diarization-community-1"
     warn "(logged in as $HF_USER). Setup continues; 'make doctor' checks again." ;;
esac
fi

# --- 2. Where the projects live ---------------------------------------------
# Nextcloud, or a folder on this Mac (owner's decision, 2026-10-15): then
# rclone.conf gets an `alias` remote pointing at the folder and the pipeline
# works on it exactly as on Nextcloud, with no network and no account. The
# Linux VM works on Nextcloud only (A2I_NEXTCLOUD_ONLY).

bold ""
# The Nextcloud address to suggest: an earlier setup's, or the one the zip
# brought (make bundle); with one, Return means Nextcloud. Else DKFZ's
# (owner, 2026-10-26), prefilled only: anyone else types theirs.
STANDARD_SERVER="https://hub.dkfz.de"
KNOWN_SERVER="$(bash scripts/nextcloud_server.sh "$SETTINGS")"
if [ -z "$KNOWN_SERVER" ] && [ "$SETTINGS" != . ]; then
  KNOWN_SERVER="$(bash scripts/nextcloud_server.sh "$(pwd)")"
fi
if [ -n "$KNOWN_SERVER" ]; then DEFAULT_CHOICE=1; else DEFAULT_CHOICE=2; fi
DEFAULT_SERVER="${KNOWN_SERVER:-$STANDARD_SERVER}"
STORAGE=""
if [ -n "${A2I_NEXTCLOUD_ONLY:-}" ]; then
  bold "2. Nextcloud"
  STORAGE=nextcloud
else
  bold "2. Where are the projects?"
  echo "     1) Nextcloud (any server: your institution's or your own)"
  echo "     2) A folder on this Mac (no Nextcloud; nothing leaves this Mac)"
fi
while [ -z "$STORAGE" ]; do
  read -r -p "   Choose 1 or 2 [$DEFAULT_CHOICE]: " choice
  choice="${choice:-$DEFAULT_CHOICE}"
  case "$choice" in
    1) STORAGE=nextcloud ;;
    2) STORAGE=local ;;
    *) fail "Type 1 or 2." ;;
  esac
done

if [ "$STORAGE" = "local" ]; then
REPO_ABS="$(pwd -P)"
HOME_ABS="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$HOME_DIR")"
LOCAL_DIR=""
for attempt in 1 2 3; do
  echo "   The folder that holds the project folders (each with Recordings/,"
  echo "   Transcriptions/ ...). It is created if it does not exist."
  read -r -p "   Folder [$A2I_WORKSPACE]: " folder
  folder="${folder:-$A2I_WORKSPACE}"
  folder="${folder/#\~/$HOME}"
  case "$folder" in /*) ;; *) folder="$PWD/$folder" ;; esac
  # Resolved first ("..", symlinks): "../Interviews" typed in the code
  # folder was refused as inside it.
  folder="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$folder")"
  case "$folder/" in
    "$REPO_ABS"/*|"$HOME_ABS"/*)
      fail "Not inside the code folder or $HOME_ABS; choose another place."
      continue ;;
  esac
  synced=""
  case "$folder" in
    "$HOME/Library/Mobile Documents"*|"$HOME/Library/CloudStorage"*|*[Nn]extcloud*|*[Dd]ropbox*|*OneDrive*)
      synced=1 ;;
    "$HOME/Documents"*|"$HOME/Desktop"*)
      # iCloud's "Desktop & Documents Folders" copies these to iCloud.
      [ -d "$HOME/Library/Mobile Documents/com~apple~CloudDocs/Documents" ] && synced=1 ;;
  esac
  case "$synced" in
    1)
      warn "This looks like a cloud-synced folder. Recordings and transcripts"
      warn "would then leave this Mac. A plain folder is the offline choice." ;;
  esac
  case "$folder/" in
    "$HOME/Documents/"*|"$HOME/Desktop/"*|"$HOME/Downloads/"*)
      warn "macOS keeps the hourly automatic runs (make schedule) out of this"
      warn "folder. The suggested $A2I_WORKSPACE has no such limit." ;;
  esac
  if mkdir -p "$folder" 2>/dev/null && [ -w "$folder" ]; then
    LOCAL_DIR="$(cd "$folder" && pwd -P)"
    break
  fi
  fail "Cannot create or write $folder."
done
[ -n "$LOCAL_DIR" ] || { fail "No usable folder after 3 tries. Nothing saved; type '$AGAIN' again."; exit 1; }
ok "projects folder: $LOCAL_DIR"
else

bold ""
bold "   Nextcloud"
# Owner's request (2026-10-26): log in in the browser, as Nextcloud's own
# client does (scripts/nextcloud_login.sh); the app password and the WebDAV
# address are then set up without copying anything. The three values by
# hand only where the server has no login flow.

# Is this the WebDAV folder of a working login? 0 yes; prints why not.
webdav_ok() {
  NC_CODE=$(printf 'user = "%s:%s"\n' "$NC_USER" "$NC_PASS" | curl -sS -K - \
    -o /dev/null -w '%{http_code}' -X PROPFIND -H "Depth: 0" "$NC_URL" 2>/dev/null)
  case "$NC_CODE" in
    207|200) ok "Nextcloud accepted the login"; return 0 ;;
    401) fail "Wrong login name or app password (HTTP 401)." ;;
    404) fail "Wrong WebDAV address (HTTP 404)." ;;
    000|"") fail "No answer from Nextcloud. Is this computer on the network (or VPN) the server needs?" ;;
    *) fail "Nextcloud answered HTTP $NC_CODE." ;;
  esac
  return 1
}

# The address: Return takes the suggested one. A wrong address, or a login
# that does not finish, is asked again (three tries) instead of stopping.
NC_OK=""
BY_HAND=""
for attempt in 1 2 3; do
  NC_SERVER=""
  while [ -z "$NC_SERVER" ]; do
    echo "   The Nextcloud address, as in the browser (for example"
    echo "   https://nextcloud.example.org)."
    read -r -p "   Nextcloud address${DEFAULT_SERVER:+ [$DEFAULT_SERVER]}: " NC_SERVER
    NC_SERVER="${NC_SERVER:-$DEFAULT_SERVER}"
    NC_SERVER="${NC_SERVER%%/index.php*}"
    NC_SERVER="${NC_SERVER%%/apps/*}"
    NC_SERVER="${NC_SERVER%%/remote.php*}"
    NC_SERVER="${NC_SERVER%/}"
    case "$NC_SERVER" in
      "") fail "Type the address." ;;
      http://*) fail "Use the https:// address."; NC_SERVER="" ;;
      https://*) ;;
      *) NC_SERVER="https://$NC_SERVER" ;;
    esac
  done
  login="$(bash scripts/nextcloud_login.sh "$NC_SERVER")"
  rc=$?
  if [ "$rc" = 0 ]; then
    eval "$login"
    if webdav_ok; then NC_OK=1; break; fi
    fail "Logged in, but the files do not open with this login."
  elif [ "$rc" = 3 ]; then
    warn "This server offers no browser login; the three values by hand, then."
    BY_HAND=1
    break
  fi
  if [ "$attempt" -lt 3 ]; then
    echo "   Check the address (copy it from the browser's address bar while on"
    echo "   Nextcloud) and the network or VPN the server needs, then try again."
  fi
done
if [ -z "$NC_OK" ] && [ -z "$BY_HAND" ]; then
  fail "No working Nextcloud login after 3 tries. Nothing saved; type '$AGAIN' again."
  exit 1
fi

if [ -z "$NC_OK" ]; then
echo "   You need three things from the Nextcloud website:"
echo "     a) your login name (as you type it when logging in)"
echo "     b) an APP PASSWORD, not your normal password:"
echo "        avatar (top right) -> Personal settings -> Security ->"
echo "        'Create new app password'. Name it audio-to-insight; copy it."
echo "     c) the WebDAV address: Files -> 'Files settings' (bottom left) ->"
echo "        WebDAV. Copy it exactly; on some servers it ends in a long ID, not your name."
echo
for attempt in 1 2 3; do
  read -r -p "   Login name: " NC_USER
  read -r -s -p "   App password (input hidden): " NC_PASS; echo
  read -r -p "   WebDAV address: " NC_URL
  NC_URL="${NC_URL%/}/"
  case "$NC_URL" in
    https://*/remote.php/dav/files/*/) ;;
    *) fail "That is not a WebDAV address (it looks like https://.../remote.php/dav/files/.../)."
       continue ;;
  esac
  echo "   Testing..."
  if webdav_ok; then NC_OK=1; break; fi
  echo "   Try again."
done
[ -n "$NC_OK" ] || { fail "Nextcloud did not accept the login after 3 tries. Nothing saved; type '$AGAIN' again."; exit 1; }
fi
fi


# --- 3. Translation and coding (optional) -----------------------------------
# One service for this computer (scripts/service_choice.sh; make service
# asks the same question alone).
choose_service

# --- 4. Pipeline folder ------------------------------------------------------

bold ""
bold "4. Pipeline folder"
# Everything lives in one folder; scripts/native.sh creates it.
DDIR="$HOME_DIR"
ok "models, working files and benchmarks go to $DDIR"

# --- Write everything --------------------------------------------------------

bold ""
bold "Writing configuration"

umask 077
{
  echo "# Generated by scripts/setup.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# Secrets. Never commit. Never paste into a chat window."
  echo
  # %q: a value with a space or a quote still reads back exactly.
  printf 'HF_TOKEN=%q\n' "$HF_TOKEN"
  if [ "$STORAGE" = "local" ]; then
    echo "# Projects in a folder on this Mac; no Nextcloud (config/rclone.conf)."
    printf "PROJECTS_FOLDER=%q\n" "$LOCAL_DIR"
  else
    printf 'NEXTCLOUD_URL=%q\n' "$NC_URL"
    printf 'NEXTCLOUD_USER=%q\n' "$NC_USER"
    printf 'NEXTCLOUD_APP_PASSWORD=%q\n' "$NC_PASS"
  fi
  service_env_lines
  printf 'RCLONE_CONF=%q\n' "$RCLONE_LINE"
  if [ -n "$KEPT_LINES" ]; then
    echo "# Kept from the earlier .env"
    printf '%s\n' "$KEPT_LINES"
  fi
} > "$ENV_FILE"
chmod 600 "$ENV_FILE"
ok "wrote $ENV_FILE (mode 600)"

# No password in rclone.conf: rclone only accepts it obscured, and the host
# may not have rclone yet to obscure it. The pipeline reads it from .env at
# startup and hands it to rclone itself (nextcloud.use_password_from_env).
if [ "$STORAGE" = "local" ]; then
  # The pipeline's rclone calls then read and write this folder; the remote
  # keeps the name nc, so config.yaml is the same either way.
  {
    echo "[nc]"
    echo "type = alias"
    echo "remote = $LOCAL_DIR"
  } > "$RCLONE_CONF"
  chmod 600 "$RCLONE_CONF"
  ok "wrote $RCLONE_CONF (projects folder: $LOCAL_DIR)"
else
  {
    echo "[nc]"
    echo "type = webdav"
    echo "url = $NC_URL"
    echo "vendor = nextcloud"
    echo "user = $NC_USER"
  } > "$RCLONE_CONF"
  chmod 600 "$RCLONE_CONF"
  ok "wrote $RCLONE_CONF (mode 600; the password stays in .env only)"
fi

if [ ! -f "$CONFIG_FILE" ]; then
  cp config/config.example.yaml "$CONFIG_FILE"
  ok "wrote $CONFIG_FILE from the example"
else
  ok "$CONFIG_FILE already exists, left alone"
fi

# --- Final safety check ------------------------------------------------------

bold ""
bold "Safety check"
leak=0
for f in "$ENV_FILE" "$RCLONE_CONF" "$CONFIG_FILE"; do
  if git ls-files --error-unmatch "$f" >/dev/null 2>&1; then
    fail "$f is TRACKED BY GIT. Type: git rm --cached $f"
    leak=1
  else
    ok "$f excluded from git"
  fi
done
[ $leak -eq 0 ] || exit 1

bold ""
bold "=============================================="
bold " Setup complete"
bold "=============================================="
echo
if [ -z "${A2I_FROM_INSTALL:-}" ]; then
  echo "Next: make doctor, then make dry-run and make run."
  echo "(A first install: bash install.sh does the rest.)"
  echo
fi

# shellcheck shell=bash
# =============================================================================
#  The translation and coding service of this computer: the one question
#  make setup asks (step 3) and make service asks alone, from
#  config/services.yaml (scripts/services.sh). One copy for both.
#
#    load_services          REMOTE_NAMES, REMOTE_KEYS, SERVICE_VARIABLES
#    read_old_services ENV  OLD_KEYS, OLD_BACKEND, OLD_LOCAL_MODEL from a .env
#    choose_service         asks; sets NEW_KEYS, BACKEND_CHOICE, LOCAL_MODEL
#    service_env_lines      prints their .env lines
#
#  Needs ok/fail/warn/bold from the caller. Keys go to curl on stdin, never
#  on its command line.
# =============================================================================

# shellcheck source=scripts/services.sh
. "scripts/services.sh"

load_services() {
  # Checked before any array is used: bash 3.2 (macOS) with set -u counts
  # an empty array as unset.
  [ -n "$(svc_names openai)" ] || { echo "config/services.yaml lists no service (docs/MAINTENANCE.md)"; exit 1; }
  REMOTE_NAMES=()
  REMOTE_KEYS=()
  local name key
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    key="$(svc_field "$name" key)"
    case "$key" in
      ""|*[!A-Z0-9_]*) echo "config/services.yaml: $name has no valid key variable (docs/MAINTENANCE.md)"; exit 1 ;;
    esac
    REMOTE_NAMES+=("$name")
    REMOTE_KEYS+=("$key")
  done < <(svc_names openai)
  # The .env variables this question owns (setup and make service rewrite
  # exactly these).
  # shellcheck disable=SC2034 # read by setup.sh and service.sh
  SERVICE_VARIABLES="AUDIO_TO_INSIGHT_BACKEND|AUDIO_TO_INSIGHT_LOCAL_MODEL|$(IFS='|'; printf '%s' "${REMOTE_KEYS[*]}")"
  OLD_KEYS=()
  for _ in "${REMOTE_KEYS[@]}"; do OLD_KEYS+=(""); done
  OLD_BACKEND=""
  OLD_LOCAL_MODEL=""
}

# One value of an existing .env (a variable name checked above).
old_value() {  # ENV-FILE VARIABLE
  # shellcheck disable=SC1090 # the .env being replaced
  ( set -a; . "$1" >/dev/null 2>&1; eval "printf '%s' \"\${$2:-}\"" )
}

read_old_services() {  # ENV-FILE
  local i
  for i in "${!REMOTE_KEYS[@]}"; do OLD_KEYS[i]="$(old_value "$1" "${REMOTE_KEYS[i]}")"; done
  OLD_BACKEND="$(old_value "$1" AUDIO_TO_INSIGHT_BACKEND)"
  OLD_LOCAL_MODEL="$(old_value "$1" AUDIO_TO_INSIGHT_LOCAL_MODEL)"
}

# key_check URL KEY: 0 accepted, 1 refused, 2 not reachable from here
key_check() {
  local code
  code=$(printf 'Authorization: Bearer %s\n' "$2" | curl -sS -o /dev/null \
    -w '%{http_code}' --max-time 15 -H @- "$1" 2>/dev/null)
  case "$code" in
    200) return 0 ;;
    401|403) return 1 ;;
    *) return 2 ;;
  esac
}
# ask_key NAME URL OLD-KEY UNREACHABLE-NOTE: sets KEY
ask_key() {
  local key
  KEY=""
  if [ -n "$3" ]; then
    KEY="$3"
    ok "the $1 key from the earlier setup is kept"
    return
  fi
  for _ in 1 2 3; do
    read -r -s -p "   $1 key (input hidden, Return to skip): " key; echo
    [ -n "$key" ] || { echo "   Skipped (make service adds it later)."; return; }
    key_check "$2" "$key"
    case $? in
      0) ok "the $1 accepted the key"; KEY="$key"; return ;;
      1) fail "The $1 refused this key. Copy it again." ;;
      2) warn "$4"; KEY="$key"; return ;;
    esac
  done
}

choose_service() {
  local i found choice model label
  bold ""
  bold "3. Translation and coding (optional)"
  echo "   Reviewed transcripts are translated into English and AI-coded by one"
  echo "   service, chosen here for this computer (make service changes it later):"
  # The services of config/services.yaml, then a model on this Mac, then none.
  # A model on the Mac needs Apple Silicon (M1 or later: Ollama on Metal),
  # never the VM.
  MACHINE="${A2I_MACHINE:-$(uname -s)/$(uname -m)}"
  LOCAL_OK=""
  [ -z "${A2I_CONTAINER:-}" ] && [ "$MACHINE" = Darwin/arm64 ] && LOCAL_OK=1
  for i in "${!REMOTE_NAMES[@]}"; do
    echo "     $((i + 1))) $(svc_field "${REMOTE_NAMES[i]}" label) ($(svc_field "${REMOTE_NAMES[i]}" where))"
  done
  LOCAL_N=$(( ${#REMOTE_NAMES[@]} + 1 ))
  NONE_N=$(( LOCAL_N + 1 ))
  if [ -n "$LOCAL_OK" ]; then
    echo "     $LOCAL_N) A model on this Mac, in Ollama: nothing leaves the Mac"
  else
    echo "     $LOCAL_N) (A model on this computer: only on a Mac with Apple Silicon, M1 or later)"
  fi
  echo "     $NONE_N) None for now"
  # The earlier choice, else the first service whose key is there, else the first.
  DEFAULT_SERVICE=1
  if [ "$OLD_BACKEND" = ollama ]; then
    DEFAULT_SERVICE=$LOCAL_N
  else
    found=""
    for i in "${!REMOTE_NAMES[@]}"; do
      [ "${REMOTE_NAMES[i]}" = "$OLD_BACKEND" ] && found=$((i + 1))
    done
    if [ -z "$found" ]; then
      for i in "${!REMOTE_NAMES[@]}"; do
        [ -z "$found" ] && [ -n "${OLD_KEYS[i]}" ] && found=$((i + 1))
      done
    fi
    DEFAULT_SERVICE="${found:-1}"
  fi
  SERVICE=""
  while [ -z "$SERVICE" ]; do
    read -r -p "   Choose 1 to $NONE_N [$DEFAULT_SERVICE]: " choice || choice=""
    choice="${choice:-$DEFAULT_SERVICE}"
    case "$choice" in
      ""|*[!0-9]*) fail "Type a number from 1 to $NONE_N." ;;
      *)
        if [ "$choice" -ge 1 ] && [ "$choice" -le "${#REMOTE_NAMES[@]}" ]; then
          SERVICE="${REMOTE_NAMES[choice - 1]}"
        elif [ "$choice" -eq "$LOCAL_N" ]; then
          if [ -n "$LOCAL_OK" ]; then SERVICE=ollama
          elif [ -n "${A2I_CONTAINER:-}" ]; then fail "The VM has no Ollama: choose another."
          else fail "A model on this computer needs a Mac with Apple Silicon (M1 or later): choose another."
          fi
        elif [ "$choice" -eq "$NONE_N" ]; then
          SERVICE=none
        else
          fail "Type a number from 1 to $NONE_N."
        fi ;;
    esac
  done
  LOCAL_MODEL="$OLD_LOCAL_MODEL"
  # Every other service's key, from an earlier setup, is kept as it was.
  NEW_KEYS=("${OLD_KEYS[@]}")
  BACKEND_CHOICE=""
  case "$SERVICE" in
    none)
      echo "   No translation or coding for now: make setup adds it later." ;;
    ollama)
      echo "   Ollama runs the model on this Mac's GPU (https://ollama.com;"
      echo "   docs/LOCAL-MODELS.md lists models that fit 16 or 24 GB). Its name as"
      echo "   ollama list  shows it, e.g. gemma4:e4b; Return names it later."
      read -r -p "   Ollama model [${OLD_LOCAL_MODEL:-none}]: " model || model=""
      LOCAL_MODEL="${model:-$OLD_LOCAL_MODEL}"
      case "$LOCAL_MODEL" in
        *cloud*) fail "$LOCAL_MODEL is one of Ollama's cloud models: the text would leave this Mac. Not saved."; LOCAL_MODEL="$OLD_LOCAL_MODEL" ;;
      esac
      [ -n "$LOCAL_MODEL" ] && ok "translation and coding with $LOCAL_MODEL, on this Mac"
      BACKEND_CHOICE=ollama ;;
    *)
      for i in "${!REMOTE_NAMES[@]}"; do
        [ "${REMOTE_NAMES[i]}" = "$SERVICE" ] || continue
        label="$(svc_field "$SERVICE" label)"
        echo "   Its key: $(svc_field "$SERVICE" key_from). Return skips it."
        ask_key "$label" "$(svc_field "$SERVICE" url)/models" "${OLD_KEYS[i]}" \
          "The $label cannot be reached from this network ($(svc_field "$SERVICE" where)): saved untested; make doctor checks it there."
        NEW_KEYS[i]="$KEY"
      done
      BACKEND_CHOICE="$SERVICE" ;;
  esac
}

service_env_lines() {
  echo "# Translation and coding: the services' keys (config/services.yaml); empty: none."
  for i in "${!REMOTE_KEYS[@]}"; do
    printf '%s=%q\n' "${REMOTE_KEYS[i]}" "${NEW_KEYS[i]}"
  done
  echo "# The service this computer translates and codes with (its name in"
  echo "# config/services.yaml; ollama with the model below); empty: the default."
  printf 'AUDIO_TO_INSIGHT_BACKEND=%q\n' "$BACKEND_CHOICE"
  printf 'AUDIO_TO_INSIGHT_LOCAL_MODEL=%q\n' "$LOCAL_MODEL"
}

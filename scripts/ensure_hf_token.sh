#!/usr/bin/env bash
# =============================================================================
#  Make sure .env holds a working Hugging Face token before a run starts.
#
#  Called by `make run` and `make dry-run` (through scripts/native.sh). If HF_TOKEN is
#  missing or still the placeholder, it asks for it (input hidden), checks it
#  against Hugging Face, and saves it to .env. Without a token, diarization
#  cannot load and a run fails hours in; asking here means it cannot be
#  forgotten.
#
#  Non-interactive (launchd, cron): never prompts, fails with a clear message.
#  The token is never echoed, logged or passed on a command line.
# =============================================================================
set -uo pipefail
ENV_FILE=".env"

ok()   { printf '  \033[32mok\033[0m    %s\n' "$1"; }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; }

if [ ! -f "$ENV_FILE" ]; then
  fail ".env not found. Type: make setup"
  exit 1
fi

# With the speaker model pack installed, diarization loads from the Mac and
# needs no token (audio_to_insight/modelpack.py).
if [ -f "${A2I_MODELS:-${AUDIO_TO_INSIGHT_HOME:-${AUDIO_TO_INSIGHT_TOP:-$HOME/audio-to-insight}/system}/models}/pyannote/speaker-diarization-community-1/PACK.json" ]; then
  exit 0
fi

current=$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d= -f2- | tr -d "\"' ")
if [[ "$current" =~ ^hf_[A-Za-z0-9]{20,}$ ]] && [[ ! "$current" =~ ^hf_x+$ ]]; then
  exit 0
fi

if [ ! -t 0 ]; then
  fail "HF_TOKEN is missing in .env and there is no terminal to ask for it."
  echo "  Type 'make run' once in Terminal, or 'make setup', to enter it."
  exit 1
fi

echo "A Hugging Face token is needed (diarization model download)."
echo "  Create a READ token: https://hf.co/settings/tokens"
echo "  Accept the terms:    https://hf.co/pyannote/speaker-diarization-community-1"
read -r -s -p "  Hugging Face token (hf_...): " token; echo

if [[ ! "$token" =~ ^hf_[A-Za-z0-9]{20,}$ ]]; then
  fail "That does not look like a Hugging Face token. Nothing saved."
  exit 1
fi

# The header is read from stdin (-H @-), so the token never shows in `ps`.
if ! printf 'Authorization: Bearer %s\n' "$token" \
    | curl -fsS -o /dev/null -H @- https://huggingface.co/api/whoami-v2; then
  fail "Hugging Face rejected that token. Nothing saved."
  exit 1
fi
ok "token accepted by Hugging Face"

tmp=$(mktemp "${ENV_FILE}.XXXXXX")
chmod 600 "$tmp"
grep -vE '^HF_TOKEN=' "$ENV_FILE" > "$tmp"
printf 'HF_TOKEN=%s\n' "$token" >> "$tmp"
mv "$tmp" "$ENV_FILE"
chmod 600 "$ENV_FILE"
ok "saved to .env (mode 600)"

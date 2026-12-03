#!/usr/bin/env bash
# =============================================================================
#  make service (sudo scripts/vm.sh service on the VM): choose this
#  computer's translation and coding service again, without the rest of
#  make setup (no Nextcloud login, no projects folder). The same question
#  setup asks (scripts/service_choice.sh); only the service's lines in .env
#  are rewritten, every other line stays as it is.
# =============================================================================

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

SETTINGS="${A2I_SETTINGS:-.}"
ENV_FILE="$SETTINGS/.env"
AGAIN="make setup"
[ -n "${A2I_SETTINGS:-}" ] && AGAIN="sudo scripts/vm.sh setup"

bold()  { printf '\033[1m%s\033[0m\n' "$1"; }
ok()    { printf '  \033[32mok\033[0m    %s\n' "$1"; }
fail()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; }
warn()  { printf '  \033[33mwarn\033[0m  %s\n' "$1"; }

# shellcheck source=scripts/ask.sh
. "scripts/ask.sh"
# shellcheck source=scripts/service_choice.sh
. "scripts/service_choice.sh"

[ -f "$ENV_FILE" ] || { fail "no settings yet: type $AGAIN first"; exit 1; }

load_services
read_old_services "$ENV_FILE"
choose_service

# Every other line kept, in its place; the service's lines (and the
# comments setup writes above them) replaced by the new ones, at the end.
umask 077
tmp="$(mktemp "$ENV_FILE.XXXXXX")" || { fail "could not write next to $ENV_FILE"; exit 1; }
{
  grep -vE "^($SERVICE_VARIABLES)=" "$ENV_FILE" \
    | grep -vE "^# (Translation and coding: the services' keys|The service this computer translates|config/services\.yaml; ollama with the model below)"
  service_env_lines
} > "$tmp"
chmod 600 "$tmp" && mv "$tmp" "$ENV_FILE" || { rm -f "$tmp"; fail "could not write $ENV_FILE"; exit 1; }
ok "wrote $ENV_FILE (the service's lines; the rest as it was)"
echo
echo "Next: make doctor (it checks the service and its model)."

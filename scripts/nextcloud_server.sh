#!/usr/bin/env bash
# =============================================================================
#  The Nextcloud address to suggest (owner's request, 2026-10-26: as easy as
#  possible). Prints the server's address (https://host, no path), or
#  nothing. Only an address, never a login or password.
#
#  From, in this order:
#    1. this Mac's .env (an earlier setup): NEXTCLOUD_URL without its
#       /remote.php/... part;
#    2. config/nextcloud-server, which `make bundle` puts into the zip from
#       the giver's own .env, so a colleague only presses Return. Not in
#       git: the repository names no server;
#    3. A2I_NEXTCLOUD_SERVER in the environment.
#
#    bash scripts/nextcloud_server.sh [CODE_FOLDER]
# =============================================================================
set -uo pipefail

DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

clean() {  # https://host[/sub], whatever was pasted after it
  local s="$1"
  s="${s%%/remote.php*}"
  s="${s%%/index.php*}"
  s="${s%%/apps/*}"
  s="${s%/}"
  case "$s" in
    https://?*) printf '%s\n' "$s"; return 0 ;;
  esac
  return 1
}

from_env="$(sed -n 's/^NEXTCLOUD_URL=//p' "$DIR/.env" 2>/dev/null | tail -1 | tr -d "\"'")"
if [ -n "$from_env" ] && clean "$from_env"; then exit 0; fi
from_file="$(head -1 "$DIR/config/nextcloud-server" 2>/dev/null | tr -d ' \r')"
if [ -n "$from_file" ] && clean "$from_file"; then exit 0; fi
if [ -n "${A2I_NEXTCLOUD_SERVER:-}" ] && clean "$A2I_NEXTCLOUD_SERVER"; then exit 0; fi
exit 0

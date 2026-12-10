#!/usr/bin/env bash
# =============================================================================
#  Log in to Nextcloud the way its own desktop client does (Login Flow v2),
#  so nobody creates an app password or copies a WebDAV address by hand
#  (owner, 2026-10-26).
#
#    bash scripts/nextcloud_login.sh SERVER
#
#  1. Asks the server for a login address and opens it in the browser.
#  2. The person logs in as usual and clicks "Grant access".
#  3. Nextcloud hands over the login name and a new app password, named
#     "audio-to-insight (this Mac)" in Personal settings, Security, where it
#     can be revoked.
#  4. The user ID (at DKFZ a long ID, not the name) comes from Nextcloud's
#     user API, and with it the WebDAV address.
#
#  Prints, on stdout only, three shell assignments for setup.sh to eval:
#  NC_USER, NC_PASS, NC_URL (quoted with printf %q). Everything for the
#  person goes to stderr. Exit 0: done; 3: this server answers but has no
#  login flow (setup then asks for the three values); 1: it failed, or no
#  answer at all (the message says).
#  Secrets never go on a command line: curl reads them from stdin.
# =============================================================================
set -uo pipefail

SERVER="${1:-}"
POLL_SECONDS="${A2I_POLL_SECONDS:-2}"
WAIT_SECONDS="${A2I_LOGIN_WAIT_SECONDS:-1200}"
AGENT="audio-to-insight ($(hostname -s 2>/dev/null || echo Mac))"

say()  { printf '%s\n' "$1" >&2; }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$1" >&2; exit 1; }

# One value from JSON on stdin, by a dotted path (a.b.c). Empty if absent.
json_get() {
  python3 -c '
import json, sys
try:
    value = json.load(sys.stdin)
    for key in sys.argv[1].split("."):
        value = value[key]
    print(value if isinstance(value, str) else "")
except Exception:
    print("")
' "$1"
}

[ -n "$SERVER" ] || fail "usage: nextcloud_login.sh SERVER"

start="$(curl -sS -X POST -A "$AGENT" "$SERVER/index.php/login/v2" 2>/dev/null)" \
  || fail "No answer from $SERVER. Is the address right, and is this Mac on the network (or VPN) the server needs?"
login_url="$(printf '%s' "$start" | json_get login)"
poll_url="$(printf '%s' "$start" | json_get poll.endpoint)"
poll_token="$(printf '%s' "$start" | json_get poll.token)"
if [ -z "$login_url" ] || [ -z "$poll_url" ] || [ -z "$poll_token" ]; then
  exit 3  # no login flow here (or no answer): setup asks by hand
fi

say "   A browser window opens: log in to Nextcloud as usual, then click"
say "   'Grant access'. If no window opens, open this address yourself:"
say "     $login_url"
# AUDIO_TO_INSIGHT_NO_BROWSER=1 (tests and harnesses) never opens a window;
# the address above is printed all the same.
if [ "${AUDIO_TO_INSIGHT_NO_BROWSER:-0}" != "1" ] && command -v open >/dev/null 2>&1; then
  open "$login_url" >/dev/null 2>&1 || true
fi
say "   Waiting for the login (up to $((WAIT_SECONDS / 60)) minutes)..."

deadline=$((SECONDS + WAIT_SECONDS))
code=""
body=""
while [ "$SECONDS" -lt "$deadline" ]; do
  answer="$(printf 'token=%s' "$poll_token" \
    | curl -sS -X POST -A "$AGENT" --data-binary @- -w '\n%{http_code}' "$poll_url" 2>/dev/null)"
  code="${answer##*$'\n'}"
  body="${answer%$'\n'*}"
  [ "$code" = 200 ] && break
  sleep "$POLL_SECONDS"
done
[ "$code" = 200 ] || fail "No login within $((WAIT_SECONDS / 60)) minutes."

server="$(printf '%s' "$body" | json_get server)"
user="$(printf '%s' "$body" | json_get loginName)"
pass="$(printf '%s' "$body" | json_get appPassword)"
[ -n "$user" ] && [ -n "$pass" ] || fail "Nextcloud's answer had no login name or app password."
server="${server:-$SERVER}"
server="${server%/}"

# The WebDAV folder is named by the user ID, which at DKFZ is not the login
# name. The credentials go to curl on stdin.
id="$(printf 'user = "%s:%s"\n' "$user" "$pass" \
  | curl -sS -K - -A "$AGENT" -H "OCS-APIRequest: true" \
    "$server/ocs/v1.php/cloud/user?format=json" 2>/dev/null \
  | json_get ocs.data.id)"
[ -n "$id" ] || fail "Logged in, but Nextcloud did not say the account's user ID."
encoded="$(printf '%s' "$id" | python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.stdin.read()))')"

printf 'NC_USER=%q\n' "$user"
printf 'NC_PASS=%q\n' "$pass"
printf 'NC_URL=%q\n' "$server/remote.php/dav/files/$encoded/"

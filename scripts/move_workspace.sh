#!/usr/bin/env bash
# =============================================================================
#  make move-workspace: move the projects folder on this Mac (setup option 2,
#  e.g. an earlier ~/Interviews) to ~/audio-to-insight/workspace, the tidy
#  layout's place (scripts/paths.sh), and point the settings at it.
#
#  One rename on the same disk: every file stays exactly as it is, nothing is
#  copied or deleted (a move to another disk is refused). Refused while a run
#  is going, and when workspace/ already has files.
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/paths.sh
. "$REPO/scripts/paths.sh"
CONF="$REPO/config/rclone.conf"
ENV_FILE="$REPO/.env"

ok()  { printf '  \033[32mok\033[0m    %s\n' "$1"; }
die() { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; exit 1; }

[ -f "$CONF" ] && grep -q '^type = alias' "$CONF" \
  || die "this Mac keeps its projects in Nextcloud: there is no folder to move"
src="$(sed -n 's/^remote = //p' "$CONF" | head -1)"
[ -n "$src" ] && [ -d "$src" ] || die "the projects folder in $CONF ($src) does not exist"
target="$A2I_WORKSPACE"
if [ "$(cd "$src" && pwd -P)" = "$(cd "$target" 2>/dev/null && pwd -P)" ]; then
  ok "the projects are already in $target"
  exit 0
fi
if [ -e "$target" ] && [ -n "$(ls -A "$target" 2>/dev/null)" ]; then
  die "$target already has files; move them away first"
fi
if pgrep -f "audio_to_insight --once" >/dev/null 2>&1; then
  die "a run is going on this Mac; let it finish, then try again"
fi
mkdir -p "$A2I_TOP" || die "could not create $A2I_TOP"
same_disk="$(python3 -c 'import os, sys; print(os.stat(sys.argv[1]).st_dev == os.stat(sys.argv[2]).st_dev)' "$src" "$A2I_TOP")"
[ "$same_disk" = True ] || die "$src is on another disk than $A2I_TOP: move it by hand, or keep it where it is"

rmdir "$target" 2>/dev/null
mv "$src" "$target" || die "could not move $src"
ok "moved $src to $target"

# Settings: the rclone remote, and the note in .env. Rewritten in place,
# every other line kept.
python3 - "$CONF" "$ENV_FILE" "$target" <<'PY' || die "could not update the settings; set them with: make setup"
import pathlib, shlex, sys
conf, env, target = sys.argv[1], sys.argv[2], sys.argv[3]
p = pathlib.Path(conf)
p.write_text("".join(
    f"remote = {target}\n" if line.startswith("remote = ") else line
    for line in p.read_text().splitlines(keepends=True)
))
e = pathlib.Path(env)
if e.exists():
    e.write_text("".join(
        f"PROJECTS_FOLDER={shlex.quote(target)}\n" if line.startswith("PROJECTS_FOLDER=") else line
        for line in e.read_text().splitlines(keepends=True)
    ))
PY
ok "settings now point to $target"

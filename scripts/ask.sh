# shellcheck shell=bash
# One rule for every yes/no question (owner, 2026-10-26): y, yes, n, no, or
# Return for the default; anything else is asked again, never read as an
# answer (a typed project name once counted as "no").
#
#   if ask_yes_no "  Start now?" N; then ...      [y/N]: Return means no
#   if ask_yes_no "  Every hour?" Y; then ...     [Y/n]: Return means yes
#
# No input at all (no terminal, end of input) counts as no.
ask_yes_no() {
  local question="$1" default="${2:-N}" hint reply
  case "$default" in
    Y) hint="[Y/n]" ;;
    *) hint="[y/N]" ;;
  esac
  while true; do
    read -r -p "$question $hint " reply || return 1
    case "$reply" in
      [Yy]|[Yy][Ee][Ss]) return 0 ;;
      [Nn]|[Nn][Oo]) return 1 ;;
      "") [ "$default" = Y ]; return ;;
      *) echo "  Please type y (yes) or n (no)." ;;
    esac
  done
}

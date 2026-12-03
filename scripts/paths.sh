# shellcheck shell=bash
# =============================================================================
#  Where everything lives: one folder (owner's decision, 2026-10-26).
#
#    ~/audio-to-insight/
#      app/        the program and its settings (.env, config/): you work here
#      system/     made by the installer: Python, speech models, working files,
#                  logs, timing data. Leave it alone.
#      workspace/  the projects, when they are on this Mac (no Nextcloud)
#      README.txt  says the same
#
#  Sourced by every script; config.home_dir() is the same rule in Python.
#  AUDIO_TO_INSIGHT_TOP moves the whole folder; AUDIO_TO_INSIGHT_HOME, the
#  system folder alone (tests do). The program must not be inside system/,
#  and system/ not inside the program: participant data (system/staging)
#  then never sits in the program's git folder.
# =============================================================================
# shellcheck disable=SC2034 # sourced: the scripts that source it use these
A2I_TOP="${AUDIO_TO_INSIGHT_TOP:-$HOME/audio-to-insight}"
HOME_DIR="${AUDIO_TO_INSIGHT_HOME:-$A2I_TOP/system}"
A2I_APP="$A2I_TOP/app"
A2I_WORKSPACE="$A2I_TOP/workspace"

A2I_README_TEXT='AUDIO-TO-INSIGHT

audio-to-insight.command
            Double-click it: the menu of everyday commands opens.
app/        The program and its settings (.env, config/).
            In Terminal: cd ~/audio-to-insight/app
            then: make menu, or make run, make dry-run, make doctor
system/     Made by the installer: Python, the speech models, working
            files, logs and timing data. Leave it alone; it is rebuilt
            when needed.
workspace/  The projects, when they are kept on this Mac instead of in
            Nextcloud: each with Recordings/ and Transcriptions/.

Guide: app/docs/INSTALL.md
'

# An environment is rebuilt when its pins change (native.sh; doctor.sh checks
# the same). Comments and blank lines do not count, so a reworded note in a
# file under requirements/ never costs a rebuild.
# shasum on a Mac, sha256sum on Debian (the VM's image): the same digest.
lock_hash() {
  if command -v shasum >/dev/null 2>&1; then
    grep -hvE '^[[:space:]]*(#|$)' "$@" | shasum -a 256 | cut -c1-16
  else
    grep -hvE '^[[:space:]]*(#|$)' "$@" | sha256sum | cut -c1-16
  fi
}

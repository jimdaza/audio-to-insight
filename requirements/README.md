# requirements/

Every Python package the pipeline installs, pinned. One pair per
environment: the `.in` file says what is wanted (the direct packages), the
`.lock.txt` file holds every exact version they pull in. `bash install.sh`
and `make update` install from these files; nobody needs to touch them.

| Environment (in `~/audio-to-insight/system/`) | What it does | Wanted | Locked |
| --- | --- | --- | --- |
| `venv` | the pipeline: WhisperX, pyannote, torch | `pipeline.in` | `pipeline.lock.txt` |
| `venv-lid` | language check before transcription | `lid.in` | `lid.lock.txt` |
| `venv-whispermlx` | Whisper on the Apple GPU | `whispermlx.in` | `whispermlx.lock.txt` |
| `venv-omnilingual` | Omnilingual (Georgian) | `omnilingual.in` | `omnilingual.lock.txt` |

`test.in` / `test.linux.lock.txt` (made by `make linux-locks`, from the
pipeline's lock, every file with its hash) are the few packages the test
suite and the lint need on a machine without the pipeline: the public
repository's automatic check on GitHub (its .github/workflows/tests.yml).

The Linux VM's image (vm/Dockerfile) installs the same versions from
`<env>.linux.lock.txt` (pipeline, lid, omnilingual), every file with its
hash; `build.in` / `build.linux.lock.txt` pin the tools that build the few
source-only packages, and `omnilingual.linux.overrides.txt` names
fairseq2n's CPU build. They are made from the Mac's locks: after any change
to those, type `make linux-locks` and commit the results with them.

Changing a version: edit the `.in` file, then re-lock. For `pipeline`: the
command in the header of `pipeline.lock.txt`. For the other three: `make
env-locks`. Commit both files together; every pinned version must be in
`docs/egress-audited.txt` (docs/EGRESS-AUDIT.md). An environment is rebuilt
when its pins change; comments and blank lines do not count.

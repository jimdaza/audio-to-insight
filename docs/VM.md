# audio-to-insight on the Linux VM

For DKFZ's Debian VM (or any Debian x86_64 machine): the pipeline runs in
Docker, on the CPU, unattended, on Nextcloud projects. On a Mac, use
docs/INSTALL.md instead.

## A. What you need

- Debian 12 or 13, x86_64, with root (sudo).
- 16 GB of memory (a run peaks at about 12 GB) and 40 GB free under
  `/srv` (the image about 8 GB, the models about 15 GB).
- A network that reaches, while installing: Docker Hub,
  snapshot.debian.org, PyPI, download.pytorch.org, GitHub (Python),
  downloads.rclone.org, fair.pkg.atmeta.com; for the first runs
  huggingface.co, download.pytorch.org, dl.fbaipublicfiles.com and
  raw.githubusercontent.com (the models). Later only Nextcloud.
  Behind a proxy: put it into `settings/vm.conf` (`HTTPS_PROXY=...`). If
  the network intercepts TLS, IT can give you its certificate: save it as
  `/srv/audio-to-insight/settings/ca.crt`.
- The Nextcloud account the VM works with, and a browser on any computer
  to log it in once.

## B. Install

    sudo apt-get install git
    sudo git clone https://github.com/jimdaza/audio-to-insight /srv/audio-to-insight/app
    cd /srv/audio-to-insight/app
    sudo scripts/vm.sh install


It goes through seven steps and says what to do if one stops; typing the
same command again goes on from there:

1. The machine: Linux x86_64, memory, disk, and swap: loading Whisper
   briefly needs about 13.4 GB, so on a 16 GB VM it offers an 8 GB swap
   file (`/swapfile`); say yes unless the VM has swap already.
2. Docker, from Debian's own packages (`docker.io`, `docker-buildx`), if
   missing: it asks first.
3. The folders: `/srv/audio-to-insight/system` (models, working files,
   logs, timing data) and `settings` (logins, `vm.conf`).
4. The image, from the committed code (about 20 minutes the first time).
5. The Nextcloud login: the address, then a link to open in any browser,
   log in and click "Grant access". Then the DKFZ API key: with it, every
   run also translates the reviewed (`_CORRECTED`) transcripts into
   `Translated/` (docs/MANUAL.md A4); Return skips it.
6. The speech test: two short public-domain readings through the whole
   chain; it downloads the English and German models once.
7. The doctor, and "Run the pipeline every 60 minutes from now on?".

## C. Use

| What | Type |
|---|---|
| Create a project in Nextcloud | `sudo scripts/vm.sh new-project "Name"` |
| What would be processed (changes nothing) | `sudo scripts/vm.sh dry-run` |
| One run now (recordings, then the reviewed transcripts to translate) | `sudo scripts/vm.sh run` |
| Only the translations waiting | `sudo scripts/vm.sh translate` |
| Is everything ready? | `sudo scripts/vm.sh doctor` |
| Runs every N minutes / stop them | `sudo scripts/vm.sh schedule 60` / `unschedule` |
| When the last and next runs are, the log's end | `sudo scripts/vm.sh status` |
| Follow the log | `sudo scripts/vm.sh logs` |
| Timings, word error rate | `sudo scripts/vm.sh bench`, `wer` |
| The logins again | `sudo scripts/vm.sh setup` |

Projects, folders, markers, the run report and the reviewers' work are
exactly as with a Mac (docs/MANUAL.md). A Mac and the VM can work on the
same projects: lock notes keep them from doing the same recording twice.

The VM's settings, in `/srv/audio-to-insight/settings/vm.conf`:
`MEMORY` (the container's limit; the VM's memory minus 2 GB), `EVERY`
(minutes between runs), `NETWORK`, and the proxy lines. `config/config.yaml`
next to it is the same file as on a Mac; leave `whisper_engine`,
`diarize_device` and `omnilingual_precision` unset (the VM refuses the
Mac's GPU settings and says which line to remove).

## D. Update and go back

    sudo scripts/vm.sh update      # git pull, a new image, speech test if needed, doctor
    sudo scripts/vm.sh rollback    # the image before the last build

A run going on during an update finishes with the image it started with.

## E. When something is wrong

| You see | Do |
|---|---|
| "Docker does not answer" | `sudo systemctl start docker` |
| The build stops at a download | the network: a proxy into `vm.conf`, a certificate into `settings/ca.crt`, or another network; then `sudo scripts/vm.sh build` |
| "killed: almost certainly out of memory" in the run report | swap missing or too small (`sudo scripts/vm.sh doctor` says so): `sudo scripts/vm.sh install` offers it; or raise `MEMORY` in `vm.conf` if the VM has more. The next run tries the recording again |
| "A run is going" | one is running already (`docker ps`); nothing to do |
| "... has no Apple GPU. Remove the ... line" | remove that line from `settings/config/config.yaml` |
| Anything else | `sudo scripts/vm.sh doctor`; the log: `/srv/audio-to-insight/system/logs/pipeline.log` |

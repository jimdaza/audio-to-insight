# Installing audio-to-insight on a Mac

For anyone installing the pipeline on a Mac, with or without Nextcloud. No
programming knowledge needed. Follow the parts in order:

- **Part A, before you start** (about 20 minutes, in a web browser): get
  everything the installer asks for.
- **Part B, install**: one command, about an hour, mostly waiting.
- **Part C, use it**.
- Part D covers updates and changing settings; Part E, GitHub instead of a
  zip.

What it does: you put interview recordings in a folder, and it writes a
transcript of each (timestamps, speakers) as a Word file for review.
Transcription runs on the Mac itself; no recording or transcript is sent
anywhere.

---

# Part A. Before you start

Tick off all five before Part B. The installer stops at anything missing,
and you would have to come back to it.

## A1. The Mac

| Check | Where |
|---|---|
| **Apple Silicon** (M1, M2, M3, M4 ...) | Apple menu, About This Mac: "Chip" |
| **16 GB memory** or more | same window: "Memory" |
| **40 GB free disk** | Apple menu, System Settings, General, Storage |
| An **administrator** account | System Settings, Users & Groups: "Admin" under your name |
| Power cable and internet | about 10 GB is downloaded once |

**Not an administrator?** The installer needs an administrator only to put
Homebrew (the tool installer) on the Mac, once. Either log in once as an
administrator and do Part B there, or ask IT to install Homebrew
([brew.sh](https://brew.sh)) and run `brew install uv ffmpeg libsndfile`.
After that, Part B works from your own account.

**Someone else already installed Homebrew on this Mac** (under another
account)? Then installing tools from your account fails with "no write
permission". The installer recognizes this and names the one command that
person runs for you.

## A2. A Hugging Face token (for telling speakers apart)

**Skip this if the code folder you got has a `model-pack` folder in it**
(normally it has: the speaker model is kept with the code, from GitHub as
well as in a zip from `make bundle`). The speaker model then comes with the
code, and nobody needs a Hugging Face account. Only without it:

1. Log in at [huggingface.co](https://huggingface.co), or sign up (free).
2. Open
   [hf.co/pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1)
   and accept the terms at the top of the page. Same account as step 3.
3. Open [hf.co/settings/tokens](https://hf.co/settings/tokens): "Create new
   token", type **Read**, name `audio-to-insight`. Copy the token (it starts
   with `hf_`) into a note for Part B.

The token only downloads models. No audio or text goes to Hugging Face.

## A3. Where the projects live: choose one

**a) A folder on this Mac** (no Nextcloud). Nothing leaves the Mac. Nothing
to prepare: the projects go into `~/audio-to-insight/workspace` (see "Where
everything goes" below). Do not choose a folder synced by iCloud Drive,
OneDrive, Dropbox or Nextcloud. Turn on FileVault (System Settings, Privacy &
Security) so the interviews are encrypted on the disk.

**b) Nextcloud** (any server: your institution's, such as DKFZ's, or your own). Only the Nextcloud address, as it appears in the
browser when you open Nextcloud (for example `https://nextcloud.example.org`).
The installer opens Nextcloud in the browser: you log in as usual and click
**Grant access**. It then sets up its own app password and finds the WebDAV
address by itself; nothing to copy. (The app password appears in Nextcloud,
Personal settings, Security, as "audio-to-insight (this Mac)", where you can
revoke it.)

The Mac must reach Nextcloud during Part B: the network you normally open
Nextcloud from, or its VPN from outside if your server needs one.

**At DKFZ: not on the Dienst network.** It blocks some of the downloads
(Python, the speech models). Install on another network (eduroam, a guest
network, home). The install ends with a speech test in English and German
that downloads their models, so afterwards the Mac transcribes English and
German from Dienst too. Another language downloads its own model at its
first recording (378 MB to 1.3 GB): do that one on another network as well.
The same if the GPU ever fails on a recording: the run then switches to the
CPU, which needs its own copy of Whisper (3 GB), downloaded that once.

**Translation and AI coding (optional)** go through one service, chosen
for this Mac at install (`make service` changes it later, nothing else):

- **The DKFZ API**: answers only inside DKFZ's network (Dienst, or the VPN
  from outside); a personal **DKFZ API key** from ITCF.
- **Helmholtz Blablador** (FZJ): from any network; a **Helmholtz Codebase
  token** (scope `read_user`, valid at most a year).
- **A model on this Mac** in [Ollama](https://ollama.com): nothing leaves the
  Mac; install Ollama and `ollama pull` the model first
  ([LOCAL-MODELS.md](LOCAL-MODELS.md) lists what fits 16 or 24 GB).
- **None for now.**

## A4. The code

The person who gives you the pipeline sends a zip file (they make it with
`make bundle`). It holds only the program (and the Nextcloud address, so
you need not type it): no passwords, no data.
Double-click it where it was downloaded: a folder `audio-to-insight-Mac`
appears. Leave it there; the installer puts it in its place.

(GitHub instead of a zip: Part E.)

### Where everything goes

Everything ends up in one folder in your home folder (Finder: Go, Home):

```
audio-to-insight/
  app/         the program and its settings: where you type the commands
  system/      made by the installer: Python, speech models, working
               files, logs. Leave it alone
  workspace/   the projects, if they are on this Mac (A3 a)
  README.txt   says the same
```

Nothing is in Documents or on the Desktop (macOS keeps the automatic runs
out of those, and iCloud may copy them).

## A5. Checklist

- [ ] A1: Apple Silicon, 16 GB, 40 GB free, administrator (or Homebrew already there)
- [ ] A2: the Hugging Face token (`hf_...`), terms accepted; not needed with a `model-pack` folder
- [ ] A3: a) folder on this Mac, or b) the Nextcloud address
- [ ] A4: the zip unpacked (`audio-to-insight-Mac`)

---

# Part B. Install

Open **Terminal** (press Cmd+Space, type `Terminal`, Return). Type `bash`
and a space, then drag the file `install.sh` from the `audio-to-insight-Mac`
folder into the Terminal window, and press Return. (Or type
`bash ~/Downloads/audio-to-insight-Mac/install.sh`.) Type only commands;
never the `$` or words like "Run:" that appear in front of commands in
messages.

It first shows the list from Part A and asks whether you have everything.
Then it moves the program to `~/audio-to-insight/app` and carries on from
there.
Then it works through seven steps, numbered on screen, and asks:

| It asks | You answer |
|---|---|
| `Start now? [Y/n]` | Return |
| The Mac's password (only if it installs Homebrew) | your login password. Nothing appears while typing; that is normal. Press Return when asked |
| `Paste the token (hf_..., input hidden)` | the token from A2 (paste, then Return; nothing appears). Not asked when the code has a `model-pack` folder |
| `Choose 1 or 2 [1]` (or `[2]`) | `2` for a folder on this Mac, `1` for Nextcloud; Return takes the one in brackets (`1` when a Nextcloud address is known) |
| `Folder [...]` (option 2) | Return for the suggested `~/audio-to-insight/workspace` |
| `Choose 1, 2, 3 or 4` (translation and coding) | `1` DKFZ API, `2` Blablador, `3` a model on this Mac (Ollama), `4` none for now |
| `DKFZ API key` or `Blablador key` (input hidden, Return to skip) | the key or token for the service chosen (1 or 2). Where it cannot be reached (the DKFZ API away from DKFZ) it is saved untested |
| `Ollama model` (option 3) | its name as `ollama list` shows it, e.g. `gemma4:e4b`, or Return to name it later |
| `Nextcloud address` (option 1) | Return for the address in brackets (`https://hub.dkfz.de`, DKFZ's, unless an earlier setup or the zip brought another), or type your server's; then log in in the browser window that opens and click Grant access. A wrong address or an unfinished login is asked again, three tries |
| `Replace it with this version, keeping its settings? [Y/n]` (only when a version is installed already) | Return: the settings carry over, the old version is kept as `app-previous-...` |
| `Create a project folder now? [y/N]` | `y`, then the study's name, e.g. `Neighborhood Health Study` (anything but y or n is asked again) |
| `Transcribe new recordings automatically, every hour? [Y/n]` | Return for yes |

Each answer is tested on the spot; a wrong one is asked again (three
tries). Step 4 then takes 20 to 40 minutes. Step 5, the speech test, asks
nothing: two short public-domain readings in English and German (from
LibriVox, shipped with the code) go through every step a real interview
goes through, which
downloads their speech models (15 to 30 minutes the first time; it skips
itself later). At the end it runs the full check by itself and prints
`Installed.`

**If it stops**, the red `STOP` message says why and what to do. Do that,
then start it again: `cd ~/audio-to-insight/app` and `bash install.sh`. It
skips everything already done.

| It stops with | Do |
|---|---|
| needs an administrator account | A1, "Not an administrator?" |
| Homebrew belongs to another user account | that person runs the one command shown, once |
| Only N GB free disk | free space, run again |
| Nextcloud: no answer, or the login did not finish | does Nextcloud open in the browser on this Mac? If not, the network or VPN you normally use it from. Run again and finish the login in the browser |
| `A download failed`, `invalid peer certificate: UnknownIssuer` or `CERTIFICATE_VERIFY_FAILED` | the network blocks downloads (at DKFZ: Dienst). Connect to another network (eduroam, a guest network, home) and run again; everything already done is kept |
| `This server offers no browser login` | it then asks for the login name, an app password and the WebDAV address (Nextcloud: Personal settings, Security; and Files, Files settings, WebDAV) |
| `cd: no such file or directory` | the program is not in `~/audio-to-insight/app` yet: start with `bash` and the dragged `install.sh` again (Part B) |

---

# Part C. Use it

Always in Terminal, inside the folder:

The easiest way: double-click **`audio-to-insight.command`** in
`~/audio-to-insight` (Finder). A Terminal window opens with the menu: the
everyday commands below by number, and a file or folder chosen by dragging
it into the window. The same menu: `make menu`.

Or type the commands, inside the program folder:

```
cd ~/audio-to-insight/app
```

| Command | Does |
|---|---|
| `make menu` | the menu of everyday commands, by number |
| `make demo` | the whole pipeline on two public-domain readings: try it first ([MANUAL.md](MANUAL.md) B2) |
| `make new-project NAME="Study name"` | creates a project folder, ready for recordings |
| `make dry-run` | shows what a run would do; changes nothing |
| `make run` | transcribes every new recording, translates the reviewed ones, AI-codes the translated ones, then stops |
| `make schedule` | does `make run` by itself every hour (`make unschedule` stops it) |
| `make doctor` | checks that everything is ready |

**A project** looks like this (in `~/audio-to-insight/workspace/`, or in Nextcloud):

```
Study name/
  audio-to-insight.project     marks the folder as a project: keep it
  Recordings/                  put the audio here; never changed by the pipeline
  Processing/                  RUN_REPORT.txt: what the last run did
  Transcriptions/
    AI_Backup/                 the untouched machine transcripts: leave as they are
    Working_On/                the transcripts for review
    Translated/                translations, written by the runs
  Analysis/
    AI_Coding/                 the AI's first coding pass (.qdpx), written by the runs
```

1. **Copy the recordings** into `Recordings/`, one folder per participant,
   named by study ID, never by name: `Recordings/ID1/ID1_interview.m4a`.
   Formats: wav, mp3, m4a, flac, ogg, opus, mp4, mkv, mov.
2. `make dry-run`, then `make run`. The first run downloads the speech
   models (several GB) and takes longer. Keep the Mac plugged in; it stays
   awake while it runs. Ctrl+C stops safely; the next run continues.
3. **Review**: each recording gets `Transcriptions/Working_On/<ID>/<recording>/`
   with `..._transcript.docx` and a copy of the audio. Correct it in Word
   while listening, replace names with study codes, then rename the file
   in place to `..._transcript_CORRECTED.docx`. The pipeline never
   overwrites a file someone edited, renamed or moved.
4. **Translate**: the next `make run` translates every `_CORRECTED` file
   into `Transcriptions/Translated/` by itself, through the service chosen
   at install (DKFZ API, Blablador or a model on this Mac:
   [MANUAL.md](MANUAL.md) A4). By hand, for a folder: `make translate-folder DIR="..."`.
5. **AI coding**: with a coding model in config.yaml, the run after that
   writes a first coding pass into `Analysis/AI_Coding/` as a `.qdpx` for
   QualCoder or MAXQDA ([MANUAL.md](MANUAL.md) A4b).

Run `make run` again whenever recordings are added; only new ones are
transcribed. More on the review: [MANUAL.md](MANUAL.md), A3 to A5.

---

# Part D. Updates and settings

**A wrong password, token or address**, or a change from Nextcloud to a
folder: `make setup`. It asks the logins again (answer `y` to "Replace its
logins?"), tests them, and saves them; settings it does not ask about, and
the DKFZ API key, are kept. The settings live in the code folder: `.env`
(hidden; Cmd+Shift+. shows hidden files in Finder) and `config/rclone.conf`.

**A new version (zip)**: as in Part B. Unzip it where it was downloaded,
type `bash` and a space, drag its `install.sh` into Terminal, Return. It
asks whether to replace the installed version: Return. Your settings carry
over by themselves; the old version is kept as
`~/audio-to-insight/app-previous-<date>` (delete it once the new one works).
Projects, transcripts and the speech models are not touched.

**A new version (GitHub, Part E)**: `make update`. It lists what changed and
re-runs the speech test only if the speech engines changed.

**An install from before 2026-10-26** (program in `~/audio-to-insight-Mac`
or Documents, projects in `~/Interviews`): one time, in Terminal:

```
cd ~/audio-to-insight-Mac          (or wherever the program is now)
make unschedule
make update                        (a zip copy: skip this line)
bash install.sh
cd ~/audio-to-insight/app
make move-workspace                (only with projects on this Mac)
make schedule
```

`bash install.sh` moves the program into `app/`, the speech models and
working files into `system/`, and builds the Python environments again (20
to 40 minutes, once; nothing is downloaded again). `make move-workspace`
moves the projects folder into `workspace/` and updates the settings.
`make doctor` says whether anything is still outside the layout.

**Removing it**: `make unschedule` first, then delete `~/audio-to-insight`
(but move `workspace/` out first if your projects are there: they are the
study's data, kept as its rules say).

**Problems**: send `make doctor`'s output and the last lines of the
command that failed to the person who gave you the pipeline. Never send
recordings or transcripts. The log (`~/audio-to-insight/system/logs/`) holds file
names and progress only.

---

# Part E. GitHub instead of a zip (optional)

Only worth it if you will use the pipeline for longer: `make update` then
fetches each new version. The repository is private.

**The owner** invites you: on GitHub, the repository, Settings,
Collaborators, "Add people", your GitHub user name.

**You:**

1. Accept the invitation: the email from GitHub, or
   [github.com/notifications](https://github.com/notifications). It expires
   after 7 days. You only need to read the code; nothing is ever uploaded
   from your Mac.
2. Install Homebrew (needs an administrator, A1): open
   [brew.sh](https://brew.sh), paste its one install line into Terminal, and
   at the end run the two or three "Next steps" lines it prints.
3. Sign in to GitHub on the Mac:
   ```
   brew install gh
   gh auth login
   ```
   Choose GitHub.com, HTTPS, "Yes" to authenticate Git, "Login with a web
   browser"; type the code it shows into the page that opens.
4. Download the code straight into its place:
   ```
   gh repo clone jimdaza/audio-to-insight-Mac ~/audio-to-insight/app
   ```
5. Install: `bash ~/audio-to-insight/app/install.sh` (Part B).

If step 4 says "Repository not found" or asks for a password, step 1 or 3
is missing: accept the invitation, or run `gh auth login` again.

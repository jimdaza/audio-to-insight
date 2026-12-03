# audio-to-insight: the manual

audio-to-insight turns interview recordings in Nextcloud into transcripts
that a person reviews. It runs on a Mac (Apple Silicon), on the Mac itself:
no audio ever goes to a cloud service. The code comes from
**jimdaza/audio-to-insight-Mac** on GitHub.

**Find your part:**

| I ... | Read | Install anything? |
|---|---|---|
| set up a new study | [A1. Create a project](#a1-create-a-project) | no |
| record interviews | [A2. Add recordings](#a2-add-recordings) | no |
| correct transcripts | [A3. Review](#a3-review) | no |
| translate transcripts | [A4. Translate](#a4-translate) | on the Mac that runs it: a DKFZ API key |
| get the AI's first coding pass | [A4b. AI coding](#a4b-ai-coding) | a coding model in config.yaml |
| try everything on public audio | [B2. The demo](#b2-the-demo) | yes (the install) |
| want to know what happened | [A5. The run report](#a5-the-run-report) | no |
| run the pipeline on a Mac | [B1. Mac](#b1-mac) | yes, once |
| see an error | [D. When something goes wrong](#d-when-something-goes-wrong) | |

---

## The big picture

```mermaid
flowchart LR
    I(["Interviewer"]) -->|"puts audio in"| R["Recordings/"]
    R -->|"read only"| P{{"audio-to-insight<br/>(on a Mac)"}}
    P -->|"untouched copy"| B["AI_Backup/"]
    P -->|"transcript + audio"| W["Working_On/"]
    W --> V(["Reviewer<br/>corrects, renames<br/>..._CORRECTED"])
    V --> T{{"Translation<br/>(DKFZ API)"}}
    T --> TR["Translated/"]
    TR --> C{{"AI coding pass<br/>(first themes)"}}
    C --> AC["Analysis/AI_Coding/<br/>.qdpx"]
    AC --> Q(["QualCoder or MAXQDA<br/>people code"])
```

Three promises, everywhere:

1. **Recordings are never changed.** Nothing writes, moves or deletes there.
2. **Your corrections are never overwritten.** Once you edit or rename a
   transcript, the pipeline leaves it alone.
3. **Audio stays on DKFZ machines.** Transcription runs on the Mac itself.

---

# A. Working with a project (no installation)

## A1. Create a project

Once per study, by the study lead.

**Easiest: the installer makes it.** At the end, `bash install.sh` asks
"Create a project folder now?". Answer `y` and type the study's name: the
project folder appears (in Nextcloud, or in the projects folder on the Mac)
with everything inside (the folders, their README.txt files and the
marker). Then:

1. **Put the recordings in its `Recordings/` folder** (A2).
2. In Nextcloud, share the project folder with the team.

The next run finds it by itself. For another study later, on the computer
that runs the pipeline:

```bash
make new-project NAME="Neighborhood Health Study"
```

It never touches a folder that already exists.

**Or by hand:**

1. Download `templates/Project_Template.zip` from this repository.
2. **Unzip it.** (Uploading the zip itself does nothing.)
3. Rename the folder `Project_Template` to your study's name. Do not rename
   anything inside it.
4. Upload the folder to Nextcloud.
5. If the pipeline runs under another person's or a shared account, share
   the folder with that account (with edit rights).

That is all: the next run finds the project by itself.

**Shortcut:** put the `audio-to-insight.project` file (from the zip) into
any folder, even an empty one. The first real run creates every missing
folder, `Recordings/` included (empty), each with its README.txt, and a
README.txt in the project folder if there is none. Then put the recordings in
`Recordings/`; the next run transcribes them.

Inside you get:

```
<Your study>/
  audio-to-insight.project     marks the folder as a project: keep it
  Recordings/                  A2: audio goes here
  Processing/                  the pipeline's notes and RUN_REPORT.txt (A5)
  Transcriptions/
    AI_Backup/                 untouched machine copies: do not edit
    Working_On/                A3: transcripts to correct
    Translated/                A4: finished translations
```

## A2. Add recordings

- Put each recording in `Recordings/<participant ID>/`, for example
  `Recordings/ID7/ID7_2026-10-01.m4a`. Use study IDs, never names.
- A file placed directly in `Recordings/` works too; its transcript is filed
  under `_unsorted`.
- Formats: wav, mp3, m4a, ogg, opus, flac, mp4, mkv, mov.
- Give every recording its own name: two files called `ID7_A.m4a` and
  `ID7_A.wav` in one folder would share one transcript, so neither is
  transcribed until one is renamed (the run report lists them). Names that
  differ only in capitals or accents count as the same name.
- Never edit or delete recordings once uploaded: they are the original.

## A3. Review

After a run, each recording has a folder `Working_On/<ID>/<recording>/` with
the transcript (`..._transcript.docx`) and a copy of the audio.

1. Open the DOCX, listen along, correct the text and speaker names, and
   replace identifying details with study codes.
2. When finished, **rename the file**: add `_CORRECTED` before `.docx`, e.g.
   `ID7_A_transcript_CORRECTED.docx`.
3. Leave it where it is. Do not move it, and never rename the folder.

Every transcript carries this note at the top, in English and German.

## A3b. Notifications on the Mac

When a run has transcribed or translated something, or something needs
you, the Mac shows a notification ("Study A: 2 transcribed, 1
translated"); so does the end of a translation by hand, of `make
translate-compare` and of `make coding-eval`. Only counts and project
names, never a file name or a word of an interview. A scheduled run with
nothing new stays quiet. The first one may ask to allow notifications for
"Script Editor" (macOS sends them through it): allow it in System Settings,
Notifications. Off: `AUDIO_TO_INSIGHT_NOTIFY=0` in `.env`.

## A4. Translate

Reviewed files are translated into English with an open model, through the
service chosen for this Mac at `make setup`: DKFZ's own API (GLM 5.3
Flash, chosen in a blind comparison),
Helmholtz Blablador (its closest equivalent) or a model on this Mac in
Ollama. Each service's model is named in `config/services.yaml`. Only `_CORRECTED`
files are translated: the rename is the sign that a person reviewed and
de-identified the transcript.

**On its own, in every run** (2026-10-29), on the Mac or the Linux VM that
has a DKFZ API key (`make setup` asks for it; on the VM `sudo scripts/vm.sh
setup`) and is on DKFZ's network (Dienst, the VPN, or the VM itself): after
a project's recordings, every `..._CORRECTED.docx` in its `Working_On`
without a translation yet is translated and saved in `Translated/`. Nobody
copies anything. Working_On is only read; a file already in Translated/ is
never replaced; English interviews are skipped. The run report lists what
was translated, what failed (tried again next run; after 3 failures it waits
for you: read the note in `Processing/_translation/`, fix the cause, delete
the note) and what is in English. Without a key the report says
"translation not configured" and nothing else changes. To switch it off:
`translation: {enabled: false}` in config.yaml. Only the translations,
without transcribing: `make translate` (VM: `sudo scripts/vm.sh translate`).

**On this Mac, with a local model (a trial; owner, 2026-10-30).** Ollama
(ollama.com) runs the model on the Mac itself; nothing leaves the Mac. In
Ollama's settings, turn its cloud features off (or start it with
`OLLAMA_NO_CLOUD=1`); cloud models are refused by the pipeline anyway.
Every model gets exactly what GLM gets on the DKFZ API: the same rules
(translate-4), the same answer format, the same 40 lines at a time, the
same checks. Which models to try, and which fit a 16 or 24 GB Mac:
[LOCAL-MODELS.md](LOCAL-MODELS.md). Pull them once (`ollama pull
gemma4:e4b` ...), then, on the same three interviews as the comparison:

```
make translate-compare DIR="/path/to/the _CORRECTED files" MODELS="gemma4:e4b qwen3.5:9b ministral-3:8b aya-expanse:8b"
```

The Mac stays awake until the last model is done (caffeinate). Each model
writes into `compare/<model>/` in that folder; a model already done is
skipped, one that fails does not stop the others. `state/translation.jsonl`
has the time, flagged lines and the exact model build of each file. If a
small model loses lines, a second run with `WINDOW=20` shows whether
shorter windows help.

**Through Helmholtz Blablador** (FZJ; cleared for interview transcripts,
2026-10-31), for someone outside DKFZ's network: choose it at `make setup`
or later with `make service`
(option 2, with a Helmholtz Codebase token), and every run and command
uses it, with Blablador's closest equivalent of DKFZ's model
(config/services.yaml). `make models` lists every model it offers and
which the pipeline can use; another of them for one command: `make
translate-file MODEL=alias-large FILE=...`. Its aliases and limits:
`config/services.yaml`.

By hand, for files on this Mac:

```
cd ~/audio-to-insight/app
make translate-folder DIR="/path/to/the folder with the _CORRECTED files"
```

Every line keeps its timestamp and speaker; every line is checked (numbers,
study codes, nothing lost), and a line that fails is marked
`[TRANSLATION CHECK: ...]` in the file, with a note at the top. Unclear
words are marked `[?]`, never guessed. Each file takes about a minute;
finished ones are skipped, so the command can simply be typed again. Ctrl+C
stops safely. A file that cannot be translated is named with the reason;
the others go on. If DKFZ's usage limit is reached, it stops and says when
the limit resets.

By hand, save each translation **directly in `Translated/`** (no subfolders),
with `_CORRECTED` replaced by `_TRANSLATED` (the command already names it so;
a run does all of this itself):

```
Working_On/ID7/ID7_A/ID7_A_transcript_CORRECTED.docx
Translated/ID7_A_transcript_TRANSLATED.docx
```

QualCoder imports only from `Translated/` ([QUALCODER.md](QUALCODER.md)).
Two participants with the same recording name (`ID1/REC001`, `ID2/REC001`)
would get the same translation name: the run report lists them under "SAME
TRANSLATION NAME"; add the participant ID to one file's name.

**A note, never a stop:** if a `_CORRECTED` file has exactly the words of
the machine transcript (nothing corrected, no name replaced by a study
code), it is still translated, and the run report lists it under "Renamed
_CORRECTED, but not one word differs from the machine transcript": check
that it really was reviewed and de-identified.

## A4b. AI coding

After translation, every run gives each translated transcript (and each
corrected English one, which needs no translation) a first, inductive
coding pass ([ANALYSIS.md](ANALYSIS.md)): themes with verbatim quotes, every
quote found in the real text or left out and counted. Whenever a
transcript was added, `Analysis/AI_Coding/` gets a new
`AI_coding_<date>.qdpx` with all of them so far: import the newest into
QualCoder (Project > Import > REFI-QDA project) or MAXQDA. Your coder name
comes first; the AI codes as its own coder. Earlier files are never
overwritten. Each transcript is coded once per model and prompt; its coding
is kept in `Analysis/AI_Coding/.results/` (delete that folder to code
everything again).

It needs a coding model (no default: `make coding-eval` compares models on
3 to 5 interviews first). For every computer using a service, the chosen
model goes into `coding_model` in `config/services.yaml`; for this computer
only, into config.yaml:

```
coding:
  model: the-model-coding-eval-chose
  reviewer: "Your Name"    # your coder name in QualCoder
```

(On a Mac set up with a model in Ollama, that model also codes.)

Without a model the run report says "coding not configured". One line about
the study helps the model; put it in the project's marker file
`audio-to-insight.project`: `coding_context: "the research question"`. A
project that should only be transcribed, never translated or coded: the
line `translate_and_code: false` in that file (docs/PROJECTS.md). Only
the coding, without transcribing or translating: `make code`. Failures are
handled as for translation: tried again next run, after 3 a note in
`Processing/_coding/` waits for you. Choosing the coding model: `make
coding-eval` ([ANALYSIS.md](ANALYSIS.md)).

## A5. The run report

After every run that changed something, `Processing/RUN_REPORT.txt` says:
what was transcribed, what needs a person and why, files that cannot be
transcribed, and transcripts still waiting for a translation (or named
differently). To be told when it changes, follow the project folder in
Nextcloud and enable file-change notifications in your Nextcloud settings
(Notifications). You are not notified of changes your own account made, so
a shared pipeline account is best.

---

# B. Running the pipeline

**Also in Processing/**: `_machines/<computer>.txt` says when each
computer last ran for the project (a report names one that has been
silent for two days: switched off, asleep or stopped); `_records/` holds a
copy of the project's timing and translation records (numbers and file
names, no text), so they survive a lost computer. A recording waits, with
a line in the report, when the computer has too little free disk space.

## B0. Installing

One guide covers it, in order: **[INSTALL.md](INSTALL.md)** (what to get
first, the one install command and its questions, and what to do if it
stops).

## The commands

| Command | Does |
|---|---|
| `make doctor` | checks everything is ready; changes nothing |
| `make dry-run` | shows what a run would do; changes nothing |
| `make run` | processes everything waiting, then stops |
| `make run ENGINE=omni` / `ENGINE=whisper` | the same, every recording with one engine (a test run; see E) |
| `make update` | gets the latest version (a GitHub copy; a zip copy is updated with a new zip, [INSTALL.md](INSTALL.md) Part D) |
| `make new-project NAME="..."` | creates a ready project in Nextcloud, or in the projects folder on the Mac (A1) |
| `make bundle` | a zip of this version for a colleague's Mac ([INSTALL.md](INSTALL.md)) |
| `make logs` | shows the log as it is written |
| `make translate` / `make code` | only the translations, or only the AI coding, waiting (both are part of every run) |
| `make demo [BACKEND=ollama MODEL=...]` | the whole pipeline on two public-domain readings (B2) |
| `make bench` / `make wer` | measurements (section E) |

Always run them inside the code folder (`cd` into it first).

## B2. The demo

`make demo` runs the whole pipeline on the two public-domain readings that
come with the code (English and German), with this Mac's real models: the
run (language check, transcription, word timing, speakers, DOCX), the
review (done by the demo in your place: it marks both transcripts
`_CORRECTED`), then translation and the AI coding pass. No interview data,
nothing in Nextcloud; its project and records are kept apart in
`~/audio-to-insight/system/demo/`, never mixed with the thesis data, and
replaced each time. At the end it lists each stage as `ok` or `MISS` and
where to look.

```
make demo                                       # the service chosen at make setup
make demo BACKEND=blablador                     # Helmholtz Blablador
make demo BACKEND=ollama MODEL=gemma4:e4b       # fully local: nothing leaves the Mac
```

The last one is the fully local path: transcription, translation and
coding on the Mac itself. Run it after every update, and before trying
anything on interviews.

## B1. Mac

The pipeline runs directly on the Mac (no Docker), all in one folder,
`~/audio-to-insight`:

```mermaid
flowchart LR
    subgraph top["~/audio-to-insight"]
        subgraph code["app/"]
            c1["the program"]
            c2["your settings and passwords<br/>.env, config/"]
        end
        subgraph run["system/ (made by the installer)"]
            r1["Python, rclone, models (about 15 GB)"]
            r2["files being processed, log,<br/>benchmarks"]
        end
        W[("workspace/<br/>projects on this Mac")]
    end
    code -->|"make run"| run
    run <-->|"or WebDAV"| NC[("Nextcloud")]
    run <--> W
```

### Install

[INSTALL.md](INSTALL.md). An install from before 2026-10-26 moves into
the one-folder layout once: INSTALL.md, Part D.

### Each time you transcribe

```bash
cd ~/audio-to-insight/app
make dry-run
make run
```

(Your code folder, if it is elsewhere. From time to time, on a GitHub copy,
`make update` first.)

- The first run downloads the models (about 15 GB in all) and starts slower.
- Keep the Mac on power with the lid open; it stays awake until the run ends.
- You see each stage as it runs, and the transcript lines once a
  recording's transcription step is done; the log file never contains
  interview text.
- Transcription and speaker separation use the Mac's graphics chip, with
  the CPU as automatic fallback. (`whisper_engine: whisperx` and
  `diarize_device: "cpu"` under `transcription:` in `config/config.yaml`
  force the CPU.)
- Stopped halfway (Ctrl+C, shut down)? Run `make run` again: finished
  transcriptions are reused, not redone.

---

# C. How a run works

For every project, then every audio file:

```mermaid
flowchart TD
    A["Find projects<br/>(folders with the marker file)"] --> B{"Folders all there?"}
    B -->|"others missing"| B2["create them"] --> C
    B -->|"Recordings missing"| X["create the folders,<br/>wait for audio"]
    B -->|"yes"| C["Next audio file"]
    C --> D{"Done already?<br/>(marker in AI_Backup)"}
    D -->|"yes"| C
    D -->|"no"| E{"Failed 3 times, or<br/>another machine on it?"}
    E -->|"yes"| R1["skip, report it"] --> C
    E -->|"no"| F["note: working on it"] --> G["copy audio to this machine"]
    G --> L["detect the language<br/>(two detectors must agree)"] --> H["transcribe in stages"] --> J["write the DOCX"] --> K{"upload"}
    K -->|"accepted"| U["AI_Backup, Working_On (if untouched),<br/>then the done-marker"] --> M["delete local copy"] --> C
    K -->|"refused"| N["keep it here;<br/>the next run uploads it"] --> C
    C -->|"no more files"| Z["write RUN_REPORT.txt"]
```

Transcription runs in stages, each saved before the next starts, so a late
problem never costs the transcription:

```mermaid
flowchart LR
    s1["1. words<br/>(Whisper)"] -->|"saved"| s2["2. word timing"]
    s2 -->|"saved"| s3["3. who speaks<br/>(pyannote)"]
    s3 --> s4["4. files"]
    s2 -.->|"fails: skipped,<br/>noted in the DOCX"| s3
    s3 -.->|"fails: skipped,<br/>noted in the DOCX"| s4
```

Steps 1 and 3 run on the Apple GPU. Step 1 is Whisper (whispermlx), or
Omnilingual for Georgian. If it fails there, the next engine does it:
Omnilingual -> Whisper on the GPU -> WhisperX on the CPU (slower; the run
report and the DOCX say so). If step 3 fails on the GPU, it runs again on
the CPU. Step 2 runs on the CPU.

| Safeguard | Prevents |
|---|---|
| done-marker, uploaded last | a half-finished recording counted as done |
| "working on it" note | two machines doing the same file |
| failure note, 3 tries | a broken file retried for ever |
| saved stages | redoing a transcription after a stop or failure |
| keeping refused uploads | losing work when Nextcloud says no |
| checking Working_On first | overwriting a reviewer's work |
| read-only Recordings | any change to the original audio |

---

# D. When something goes wrong

Every run ends with a report (on screen, in the log, and in
`Processing/RUN_REPORT.txt`). Find the message:

| Message | Meaning | What to do |
|---|---|---|
| No project found | no folder with the marker file is visible | unzip the template (A1), upload the folder, share it with the pipeline's account |
| TEXT IS MISSING (DOCX), or TEXT MISSING (run report) | the speech model hit its length limit in long passages; common in some languages, e.g. Georgian | transcribe it again with shorter chunks: `transcription: chunk_size: 10` in `config/config.yaml` (or, once: `AUDIO_TO_INSIGHT_CHUNK_SIZE=10 make run`), after deleting its folder in `Transcriptions/AI_Backup` |
| LANGUAGE UNCERTAIN (run report), or "Language check: UNCERTAIN" (DOCX) | the two language detectors disagreed, or could not run (the reason follows) | nothing to do: it was transcribed with Whisper (or the engine a `make run ENGINE=...` forced). Check the language in the DOCX; "did not run ... make update" means this Mac needs `make update` |
| GPU FALLBACK (run report), or "fallback: ..." on the DOCX's Engine line | the planned engine could not transcribe it on the Mac's graphics chip, so the next one did (Omnilingual -> whispermlx -> WhisperX on the CPU, slower) | nothing; the transcript is fine. If it happens every time, the reason says why; "make update" if it says not installed |
| (want a recording transcribed again) | | delete its folder in `Transcriptions/AI_Backup`; the next run redoes it. A reviewer's file in Working_On is never overwritten |
| Project ... set up. Put the interview audio in Recordings | the marker was put into a folder without `Recordings/`: the run created the folders | put the audio in `Recordings/`, one folder per participant ID |
| waiting (would be transcribed) | normal in a dry run | `make run` |
| transcribed, waiting on this machine to upload | Nextcloud refused an upload | nothing: the next run uploads it |
| in progress on another machine | another machine is on it | wait (a note older than a day is ignored) |
| needs attention (failed repeatedly) | failed 3 times | open the `.failed.json` named in the report, fix the cause, delete that file |
| cannot transcribe: not an accepted audio format | file type not in the list | convert it, or add the type to `audio_formats` in `config/config.yaml` |
| cannot transcribe: empty file | 0 bytes | upload the recording again |
| Working_On left as it is | a reviewer worked there | nothing: the new transcript is in AI_Backup |
| speaker diarization skipped | speakers not separated | usually the Hugging Face terms ([INSTALL.md](INSTALL.md), A2); the DOCX header says why |
| killed: almost certainly out of memory | not enough memory | close other apps and run again; finished stages are reused |
| Nextcloud refused an upload ... Server's reason | Nextcloud said no | the reason is in the message |
| could not read the Processing notes ... 503 Service Unavailable | Nextcloud kept refusing one note, even after waiting twice | if it repeats on the next run, that note is broken on the server: delete the `.lock` file named in the message in the web interface (it is only a note) |
| not set up yet / needs an updated environment | installation incomplete or old | `bash install.sh` or `make update` |
| Cannot reach Nextcloud | the Mac is offline, off the VPN, or the app password changed | connect (does Nextcloud open in the browser?), then run again; `make doctor` checks; a new app password: `make setup` |
| Not translated: ... timed out, or cannot reach llm-api.aic.dkfz.de | the DKFZ API answers only inside DKFZ's network | connect to Dienst or the VPN, then the same command again (finished files are skipped) |
| the server's usage limit is reached ... it resets at | DKFZ's token limit for the key | wait until the time it names; then the same command again |
| `[TRANSLATION CHECK: ...]` in a translation | that line failed an automatic check (a number or study code missing, a note added) | compare that line with the source; the rest of the file is fine |

When in doubt: `make doctor`. It checks everything, changes nothing, and
says what to fix.

---

# E. Measuring (thesis data)

| Command | Gives |
|---|---|
| `make bench` | time per stage, speed relative to audio length, peak memory, exact software versions; each setup (engine, precision, with or without language ID, and rows from the older Docker setup) reported separately |
| `make wer` | word error rate of each machine transcript against its `_CORRECTED` version, in `state/wer.csv` (numbers only), one row per engine |
| `state/translation.jsonl` | one row per translated file: model, prompt, lines, flagged lines, seconds and tokens (numbers and file names only) |

Every transcribed file also gets a line in the log and on screen:

```
Timing: Pilot Test: DE/DE2.ogg: 42.3 min audio in 18.1 min (0.43x real time); transcription 812 s, alignment 95 s, diarization 140 s (mps)
```

The same numbers, one row per file, are in
`~/audio-to-insight/system/state/bench.jsonl`. Total time covers download,
transcription and the DOCX, not the upload. `(mps)` or `(cpu)` says where
speakers were separated.

## Comparing the engines on the same recordings

A normal `make run` picks the engine by language: Omnilingual for Georgian,
Whisper for everything else. To have a whole project transcribed by both:

```bash
make run ENGINE=whisper     # every recording with Whisper
make run ENGINE=omni        # every recording with Omnilingual
```

Each engine's files in AI_Backup end in its own letters, `.w` (Whisper) or
`.om` (Omnilingual), for example `REC001_transcript.w.docx` and
`REC001_transcript.om.docx`, so neither run overwrites the other, and a
forced run skips only the recordings that engine has already done.
Reviewers still get one transcript per recording in Working_On, from the
engine that did it first; the second engine's is in AI_Backup only. Once a
transcript is corrected, `make wer` scores every engine's version against it.

Tag a release (`git tag v0.x.y`) before any run that produces thesis data.
Details: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

More detail, when you need it: [INSTALL.md](INSTALL.md) (installing),
[MAINTENANCE.md](MAINTENANCE.md) (how the Mac is set up, scheduled runs, several Macs, upkeep),
[PROJECTS.md](PROJECTS.md) (folders), [DATA-PROTECTION.md](DATA-PROTECTION.md),
[ANALYSIS.md](ANALYSIS.md) (AI pre-coding).

# Projects

The pipeline can serve several studies at once. Each one is a **project**: a
folder anywhere the pipeline's Nextcloud account can open (its own files, or a
folder shared with it), with a fixed set of folders inside and one small file,
`audio-to-insight.project`, that marks it as a project.

---

## Starting a new project

Easiest: `make new-project NAME="Project name"` on the machine that runs the
pipeline (also offered at the end of `bash install.sh`). It creates the folder
with the full layout, the README files and the marker, then says what to do
next: copy the recordings into `Recordings/` and share the folder. It refuses
a name that already exists in Nextcloud, and never writes inside
`Recordings/` (its instructions go into the project's README.txt).

By hand:

1. Take `templates/Project_Template.zip` from this repository and send it to
   the project team.
2. They unzip it and rename the top folder, `Project_Template`, to the project
   name, for example `Neighborhood Health Study`.
3. They upload the whole folder to Nextcloud, and make sure the account the
   pipeline uses can open it (share it with that account if needed).
4. That is all. The next run finds the folder by its
   `audio-to-insight.project` file. `make dry-run` shows which projects were
   found and what would be processed, without changing anything.

Nothing is added to `config/config.yaml`. A folder without the marker is never
touched, even if it contains a `Recordings` folder. Deleting the marker makes
the pipeline ignore that project from the next run on.

The marker is plain text, all comments in the template. It takes two
optional lines (without the `#`):

- `coding_context: "the research question"`: one line about the study for
  the AI coding pass.
- `translate_and_code: false`: **transcription only** for this project. Its
  recordings are transcribed and reviewed as usual, but no reviewed file is
  translated or AI-coded, not even by `make translate` or `make code`. The
  run report says so. Without the line, both are on. Use it for a study
  that already has its own translations, or one where only the transcripts
  are wanted for now. Only `true` or `false` is accepted; anything else
  stops the project with the line to fix.

Projects are searched
for up to `discover_depth` folder levels deep (default 4), so a project inside
a group or shared folder is found too.

Nobody types the inner folder names, so they cannot be misspelled. Each folder
in the zip has a README.txt explaining what goes there.

---

## The layout

```
<Project name>/
  Recordings/<participant ID>/   audio, put here by the interviewer
  Processing/<participant ID>/   the pipeline's lock and failure notes
  Transcriptions/
    AI_Backup/                   untouched machine output, for comparison
    Working_On/                  reviewer DOCX plus audio, corrected by hand
    Translated/                  translation finished; QualCoder imports here
```

The pipeline reads `Recordings`, uses `Processing`, and writes to `AI_Backup`
and `Working_On`. It never touches `Translated`; that is a human step.

Review status is in the file name, not in a folder. When a transcript is
corrected and de-identified, the reviewer renames it in place, adding
`_CORRECTED` to the end of the name (`ID1_REC001_transcript_CORRECTED.docx`).
Nothing is moved or copied between folders. Every DOCX says so, in English and
German, and so does the `Working_On` README. A renamed DOCX is the reviewer's
work: the pipeline never overwrites it. Rename the file, never its folder: a
renamed folder looks missing, and the pipeline would put a fresh copy back.
Track progress across the project in your own master list as before.

The layout is defined once, in `src/audio_to_insight/layout.py`. The zip is
generated from it with `make project-template`, and a test fails if the two
ever disagree.

---

## What a run checks

At the start of each run, for every project:

- **Project folder not found:** error, project skipped. Usually the name in
  `config.yaml` differs from Nextcloud (spaces, capitals, a typo).
- **`Recordings` missing** (a marker put into an empty folder): a real run
  creates it empty, plus every other missing folder and a project README.txt
  if there is none, then waits for audio. Nothing is ever written inside
  `Recordings/`.
- **Any other folder missing** (`Processing`, `AI_Backup`, `Working_On`,
  `Translated`): a real run creates it, with its README.txt; a dry run says
  it would. So a project needs only its marker and `Recordings/`. A
  `Processing` folder that Nextcloud lists but cannot open (a deleted folder
  can linger like that) counts as missing.
- **A created folder still cannot be opened:** for a folder the pipeline
  writes to, the project is skipped with an error (create the folder again
  in the Nextcloud web interface); for `Translated`, a warning only.

One broken project never stops the others, and a folder that cannot be
opened during the project search is reported and skipped, never fatal.

---

## One layout for every project

Every project uses the standard layout above. Folder mappings for older
layouts are no longer read (owner's decision, 2026-10-26: no study uses
one): a marker or a `config/config.yaml` entry that still has a `folders:`
section is refused, the project is skipped, and the log says to remove
those lines. `config/config.yaml` can still list a project by name under
`nextcloud.projects`, to process a folder even without a marker.

## What a run may write, and what it never touches

**Recordings are read-only.** The pipeline downloads a local copy to
transcribe and never writes, moves, renames or deletes anything under
`Recordings/`. This is enforced where every Nextcloud call is made, so no bug
elsewhere can get round it. Reviewers get their own audio copy in Working_On,
copied from Recordings on the server (a copy only, never a move), so the
laptop does not upload it again.

**Processing/** holds only small notes, per recording:

- `<recording>.lock`: a machine is transcribing it right now. Removed when it
  finishes.
- `<recording>.failed.json`: the last failure (error, machine, time, number of
  attempts). Retried automatically up to 3 times; after that the recording is
  reported as needing attention until someone deletes the note.

**Every run ends with a report** listing each recording that is not done and
why (waiting, in progress elsewhere, failed, needs attention), and every file
in Recordings that cannot be transcribed (not audio, or empty). `make
dry-run` gives the same report and writes nothing.

Every audio file in Recordings is transcribed, wherever it sits. One placed
directly in `Recordings/`, outside a participant folder, gets its outputs
filed under `_unsorted` (`AI_Backup/_unsorted/...`, `Working_On/_unsorted/...`);
one in a subfolder of a participant folder keeps the participant, and the
subfolder becomes part of the name (`ID1/session2/REC001.m4a` becomes
`ID1/session2__REC001`). The recordings themselves are never moved.


For each recording, the pipeline first reads its AI_Backup and Working_On
folders in Nextcloud:

- **AI_Backup holds a completion marker:** done, on whichever machine.
  Skip; nothing is written. Markers carry the engine: `.complete.w.json`
  (Whisper), `.complete.om.json` (Omnilingual); the plain `.complete.json`
  of earlier runs counts as Whisper's. A normal run skips a recording with
  any marker; a run forced to one engine (`make run ENGINE=omni`) skips only
  one that engine has already done.
- **No marker (for that engine):** transcribe. The new machine output,
  every file named with the engine's ending (`REC001_transcript.w.docx`,
  `REC001.om.txt`), replaces that engine's files in AI_Backup; another
  engine's files stay.
- **Working_On** is decided before AI_Backup is replaced:
  - empty or absent: the DOCX is uploaded, and the audio is copied there
    from Recordings on the server (uploaded from the laptop only if that
    fails, or if the recording changed since it was downloaded); an audio
    copy already there is left as it is;
  - only the pipeline's DOCX, byte-identical (size and hash) to the AI_Backup
    copy made by the same engine: that untouched DOCX is replaced;
  - anything else (the DOCX edited in place, renamed to `_CORRECTED`, moved
    away, any extra file or folder, or identity cannot be proven): **nothing
    is written to that folder**, and the log says why. The new transcript is
    then in AI_Backup only.
  - Reviewers get one transcript per recording, always named
    `..._transcript.docx` in Working_On: a second engine's output (a forced
    test run) goes to AI_Backup only.

The marker is uploaded last. `make dry-run` prints the decision for every
recording and writes nothing.

## Ending a project

1. The folder's owner unshares it from the pipeline's account (or deletes its
   `audio-to-insight.project` file). From the next run on, the pipeline no
   longer sees it.
2. On each machine that ran it:

   ```bash
   make forget-project NAME="Pilot Test"            # shows what would go; changes nothing
   make forget-project NAME="Pilot Test" CONFIRM=1  # removes it
   ```

   This removes the local completion records and every log line naming the
   project. Benchmark rows are kept, because they are thesis data with no
   interview content; add `DROP_BENCH=1` to remove them too. Nothing in
   Nextcloud is touched.

Log lines are matched by the project name and its folder name, so check the
counts in the first command before confirming: a very short or generic name
(such as "Data") could also match unrelated lines.

## Notes

- **Participant IDs only need to be unique within a project.** Local state is
  kept per project, so `ID1/REC001.m4a` in two projects are two recordings.
- **Several machines** coordinate through lock notes in `Processing/`; see
  docs/MAINTENANCE.md, "Several Macs".
- **Benchmark rows** (`bench.jsonl`) and the DOCX header record the project
  name.
- **Keep `~/audio-to-insight` out of anything that
  syncs or indexes files** (iCloud "Desktop & Documents", the Nextcloud
  desktop client, AI assistants with folder access): `staging/` briefly
  holds interview audio.

"""The standard project folder layout, defined once.

Every project is one folder in Nextcloud with the same skeleton inside it. The
skeleton is shipped as templates/Project_Template.zip (generated from this
module by scripts/make_project_template.py), so a new project is "unzip, rename
the top folder, upload" and nobody types a folder name by hand.

Folder roles, in the order a recording moves through them:

    Recordings/<participant ID>/   audio, dropped here by the interviewer
    Processing/<participant ID>/   the pipeline's lock and failure notes
    Transcriptions/AI_Backup/      untouched machine output, for comparison
    Transcriptions/Working_On/     reviewer DOCX plus audio, corrected by hand
    Transcriptions/Translated/     translation finished; QualCoder imports here
    Analysis/AI_Coding/            the AI's first coding pass, a .qdpx per update

The pipeline writes the translations into Translated and the AI coding into
Analysis/AI_Coding (docs/design/AI-CODING.md); people review both. Review status is in the file name, not in a folder: the reviewer
renames the DOCX to ..._CORRECTED.docx when it is corrected and de-identified
(owner's decision; moving files between folders proved error-prone).
"""

from __future__ import annotations

# Role -> path relative to the project folder. Order is the workflow order.
FOLDERS: dict[str, str] = {
    "recordings": "Recordings",
    "processing": "Processing",
    "ai_backup": "Transcriptions/AI_Backup",
    "working_on": "Transcriptions/Working_On",
    "translated": "Transcriptions/Translated",
    "ai_coding": "Analysis/AI_Coding",
}

# Without these the pipeline cannot run for a project, so it skips it.
REQUIRED = ("recordings", "processing", "ai_backup", "working_on")

README_NAME = "README.txt"

# A folder that contains this file is a project; every run finds it on its
# own. Nobody edits config.yaml for a new project. Shipped in the template zip.
MARKER_NAME = "audio-to-insight.project"

MARKER_TEXT = """\
# audio-to-insight project marker
#
# This file tells the transcription pipeline that this folder is a project.
# Every folder that contains it is found and processed automatically; nothing
# else needs to be set up. Delete this file to make the pipeline ignore the
# folder entirely.
#
# Optional: one line about the study for the AI coding pass (the research
# question), without the "#":
# coding_context: "experiences of access to health care"
#
# Optional: transcription only, no translation and no AI coding in this
# project (both are on unless this line is there), without the "#":
# translate_and_code: false
"""

# What each folder is for, written into the template as README.txt so the
# instructions travel with the folders. Plain ASCII, short lines.
READMES: dict[str, str] = {
    "": """\
PROJECT FOLDER

The file audio-to-insight.project marks this folder as a project: the
transcription pipeline finds it on its own. Do not delete or rename it.

1. Rename this folder to the project name, e.g. "Neighborhood Health Study".
2. Upload the whole folder to Nextcloud.
3. Make sure the account the pipeline uses can open the folder (share it
   with that account if it is not yours). Nothing else needs to be set up.

Do not rename, move or delete the folders inside. The pipeline finds them by
name. Each folder has its own README.txt saying what goes there.
""",
    "Recordings": """\
RECORDINGS

Put interview audio here, one folder per participant, named with the
participant's study ID:

    Recordings/ID1/REC001.m4a
    Recordings/ID1/REC002.m4a
    Recordings/ID2/REC001.m4a

Use study IDs, never names. Audio placed directly in Recordings, outside a
participant folder, is transcribed too and its transcripts are filed under
"_unsorted". Subfolders inside a participant folder are fine; they become
part of the transcript's name.

The pipeline only reads these files. It never moves, renames, changes or
deletes anything in Recordings.
""",
    "Processing": """\
PROCESSING

Managed by the pipeline. Leave it alone.

It holds small notes only, one folder per participant: a .lock note while
a machine transcribes a recording, and a .failed.json note if it failed. The
recordings themselves never leave Recordings. A lock note older than a day is
left over from a crash and is ignored.

RUN_REPORT.txt says what the last run did and what needs a person: recordings
that failed repeatedly, files that cannot be transcribed, and transcripts
still waiting for translation. It is rewritten only when something changed,
so following this folder in Nextcloud tells you when to look.
""",
    "Transcriptions": """\
TRANSCRIPTIONS

The transcript stages, in order:

    AI_Backup    machine output, never edited
    Working_On   being corrected by a reviewer; renamed ..._CORRECTED.docx
                 when corrected and de-identified, ready for translation
    Translated   translation finished
""",
    "Transcriptions/AI_Backup": """\
AI_BACKUP

Written by the pipeline. Do not edit anything here.

The untouched machine transcript of every recording (JSON, SRT, TXT, DOCX),
kept so the corrected version can be compared against it. The ending says
which engine made it: .w = Whisper, .om = Omnilingual (for example
REC001_transcript.om.docx). A recording transcribed by both has both.
""",
    "Transcriptions/Working_On": """\
WORKING_ON

One folder per recording, with the transcript DOCX and a copy of the audio.

When you have finished reviewing a transcript, please add _CORRECTED to the
end of its file name (e.g. ID1_REC001_transcript_CORRECTED.docx) and keep it
in its folder. That way everyone can see it is ready for translation. The
pipeline never overwrites or deletes your work here. Thank you!

---

Ein Ordner pro Aufnahme, mit dem Transkript (DOCX) und einer Kopie der
Audiodatei.

Wenn Sie mit der Durchsicht eines Transkripts fertig sind, h\u00e4ngen Sie
bitte _CORRECTED an das Ende des Dateinamens an (z. B.
ID1_REC001_transcript_CORRECTED.docx) und lassen Sie die Datei in ihrem
Ordner. So sehen alle, dass sie bereit zur \u00dcbersetzung ist. Die Pipeline
\u00fcberschreibt oder l\u00f6scht Ihre Arbeit hier nie. Vielen Dank!
""",
    "Transcriptions/Translated": """\
TRANSLATED

Finished translations of reviewed transcripts. This is the version imported
into QualCoder for coding. Nothing is imported from any other folder.

Please save each translation directly in this folder (no subfolders), with
_CORRECTED in the name replaced by _TRANSLATED:

    ID1_REC001_transcript_CORRECTED.docx  ->  ID1_REC001_transcript_TRANSLATED.docx

Processing/RUN_REPORT.txt lists corrected transcripts still waiting for a
translation, and files here that are named differently. Thank you!

---

Bitte speichern Sie jede \u00dcbersetzung direkt in diesem Ordner (ohne
Unterordner) und ersetzen Sie _CORRECTED im Namen durch _TRANSLATED:

    ID1_REC001_transcript_CORRECTED.docx  ->  ID1_REC001_transcript_TRANSLATED.docx

Processing/RUN_REPORT.txt zeigt, welche korrigierten Transkripte noch auf eine
\u00dcbersetzung warten und welche Dateien hier anders benannt sind. Vielen Dank!
""",
    "Analysis": """\
ANALYSIS

The analysis of the project's transcripts. AI_Coding holds the AI's first
coding pass; the team's own coding happens in QualCoder or MAXQDA.
""",
    "Analysis/AI_Coding": """\
AI_CODING

Written by the pipeline: an AI's first, inductive coding pass over the
translated transcripts (and the corrected English ones), for people to
review. Not analysis results.

AI_coding_<date>.qdpx is a complete project for QualCoder (Project >
Import > REFI-QDA project) or MAXQDA (Import > REFI-QDA project). A new one
is written whenever transcripts were added; earlier ones are never
overwritten. Import the newest. Your coder name comes first; the AI codes as
its own coder, so its codes never mix with yours. Every AI quote was found
in the real text; quotes it could not find were left out and counted.

The hidden .results folder keeps each transcript's coding, so a transcript
is coded only once per model and prompt. Do not edit it. To code everything
again, delete the folder.
""",
}


def root_readme() -> str:
    """The project's README.txt written by the pipeline, with the Recordings
    instructions included, because nothing is written inside Recordings/."""
    return READMES[""] + "\n---\n\n" + READMES["Recordings"]


def all_dirs() -> list[str]:
    """Every directory in the skeleton, parents before children."""
    dirs: set[str] = set()
    for rel in FOLDERS.values():
        parts = rel.split("/")
        for i in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:i]))
    return sorted(dirs)

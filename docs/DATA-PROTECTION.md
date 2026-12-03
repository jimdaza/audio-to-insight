# Data protection

How audio-to-insight keeps interview data in-house. This describes the
software; each study's ethics approval and its data-protection officer
decide how it is used.

## Speech stays on the machine

Recordings are transcribed on the computer that runs the pipeline: a Mac
(on its own graphics chip) or a Linux server inside the institution. There
is no cloud speech recognition, and speech recognition offered by an
outside service is refused by name. Models are downloaded once and then
load without the network.

## Files stay where the team keeps them

The pipeline works in the institution's own file storage (Nextcloud) or in
a folder on the Mac. It only reads the recordings: it never changes, moves
or deletes them, and it never deletes or overwrites a reviewer's work.
Interview data does not stay on the computer once it is back in the shared
storage.

## People de-identify, not the software

Reviewers correct each transcript and replace names and other identifiers
with study codes. Only a transcript they have marked as reviewed goes on to
translation and the first AI coding pass.

## Translation and AI coding

Reviewed transcripts are translated and given a first coding pass through
a language-model service chosen for each computer: a service run inside
the institution, a research service of the Helmholtz Association, or a
model on the Mac itself, so that nothing leaves the computer. A service is
used only after a data-protection decision for it. A study can switch
translation and AI coding off entirely.

## No usage reports

Every package the pipeline installs was checked for usage reporting, and
every such report is switched off. The pipeline's own records hold numbers
and file names only, never interview text.

## Nothing in the code repository

Recordings, transcripts and keys never enter the code repository; checks
that run before every commit refuse them.

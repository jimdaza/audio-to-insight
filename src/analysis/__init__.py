"""AI coding: reviewed transcripts -> .qdpx (REFI-QDA, for QualCoder and
MAXQDA).

One engine (coding.py) for both uses: coding in every run
(audio_to_insight/coding_step.py) and the coding evaluation
(coding_eval.py, make coding-eval), which chooses the model. It reads
reviewed, de-identified transcripts, asks a language model for candidate
themes with verbatim supporting quotes, keeps only quotes that really occur
in the text, and writes a REFI-QDA project. The AI is recorded as its own
coder, so its suggestions never mix with human coding and can be compared
with it.

It runs in the pipeline's own environment, through the pipeline's one model
client (audio_to_insight.llm), with the service chosen for the computer
(config/services.yaml); never an automatic fallback. See docs/ANALYSIS.md.
"""

"""Which language is this recording? Two independent detectors, no marker.

A try-out (owner's test, 2026-10-09), outside the pipeline: can the language
be detected reliably enough to route a recording to the right engine?

    python lid.py WAV OUT_DIR [--stem NAME] [--windows 5]

WAV: 16 kHz mono 16-bit PCM (made by lab/asr_trial.sh). The recording is
sampled at several points spread over its length (the loudest stretch near
each point, so silence is not judged), and each sample is judged by:

  VoxLingua107  SpeechBrain's audio language ID (107 languages, Apache-2.0),
                on 10 s stretches;
  Whisper       large-v3's own detection (faster-whisper, as the pipeline),
                on 30 s stretches.

Each detector's answer is its majority over the samples. Verdict: the
language when both detectors agree and each has a clear majority, otherwise
UNCERTAIN, with what each said. Writes <stem>.lid.json in OUT_DIR (codes and
numbers only, no text). The algorithm lives in the pipeline's
src/audio_to_insight/lid_runner.py; this is its try-out front end.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# The pipeline's own language ID (src/audio_to_insight/lid_runner.py), so the
# try-out and a pipeline run judge a recording the same way.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src" / "audio_to_insight")
)
# No usage reports, ever (CLAUDE.md, hard rule 7; docs/EGRESS-AUDIT.md): set
# before any library is imported, the same list as scripts/privacy_env.sh.
PRIVACY_ENV = {
    "PYANNOTE_METRICS_ENABLED": "false",
    "OTEL_SDK_DISABLED": "true",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "WANDB_MODE": "disabled",
    "DISABLE_SAFETENSORS_CONVERSION": "true",
}
os.environ.update(PRIVACY_ENV)
os.environ.pop("PYANNOTEAI_API_KEY", None)

from lid_runner import RATE, detect, read_wav


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lid")
    p.add_argument("wav", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--stem", default=None)
    p.add_argument("--windows", type=int, default=5)
    args = p.parse_args(argv)

    audio = read_wav(args.wav)
    stem = args.stem or args.wav.stem
    cache = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
    print(f"lid: {len(audio) / RATE / 60:.1f} min, {args.windows} samples", flush=True)

    found = detect(audio, args.windows, cache / "speechbrain" / "voxlingua107")
    vox, whi = found["voxlingua107"], found["whisper_large_v3"]
    report = {"recording": stem, **found}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{stem}.lid.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"  VoxLingua107: {vox['language']} {vox['votes']} (p {vox['probability']}, {vox['seconds']}s)\n"
        f"  Whisper:      {whi['language']} {whi['votes']} (p {whi['probability']}, {whi['seconds']}s)\n"
        f"  Verdict:      {found['verdict']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

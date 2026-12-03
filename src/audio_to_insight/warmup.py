"""The speech test at install (owner's decision, 2026-10-28).

    python -m audio_to_insight.warmup [--force]      (make warmup)

Two short public-domain readings that ship with the code (speech-test/:
English and German, 45 seconds each from LibriVox, credited in its
NOTICE.txt, checked against PACK.json) go through exactly what a run does:
the 16 kHz copy, language ID, the engine the route table picks (Whisper on
the Apple GPU on a Mac, WhisperX on the CPU elsewhere), word alignment,
speaker detection and the DOCX. Whatever that needs is downloaded now,
through the same offline-first path a run uses (hard rule 7), so a Mac on
a network that blocks downloads (DKFZ's Dienst) can transcribe English and
German without any download afterwards, and the install proves the whole
chain works on this Mac before a real interview arrives.

One copy of Whisper per machine (owner, 2026-10-28): on an Apple Silicon
Mac the language check uses the GPU's files too, and the CPU's copy (3 GB)
is fetched only if a run ever falls back to the CPU; on a CPU machine (the
VM) there is only the CPU's copy.

Other languages still download their own models at their first recording:
each alignment model is 378 MB (Spanish) to 1.3 GB (Arabic), over the
owner's 300 MB limit for this test.

Nothing of it leaves the Mac or touches a project: no interview audio, a
temporary folder that is deleted afterwards, no benchmark row (thesis data),
nothing in Nextcloud. A passed test is recorded in state/speech-test.json
with a key of the environments' locks and the model settings; it runs again
only when those change, or with --force.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from audio_to_insight import docx_export, engines, language_id, transcribe
from audio_to_insight.config import Config, home_dir

logger = logging.getLogger(__name__)

STATE_NAME = "speech-test.json"
REPO = Path(__file__).resolve().parents[2]

# The recordings, one per language (speech-test/NOTICE.txt says whose).
SPEECH_TEST = REPO / "speech-test"
LANGUAGES = ("en", "de")


class SpeechTestError(RuntimeError):
    pass


def recording(code: str, folder: Path = SPEECH_TEST) -> Path:
    """The language's recording, checked against PACK.json: a damaged or
    replaced file is refused, never transcribed."""
    path = folder / f"{code}.flac"
    try:
        facts = json.loads((folder / "PACK.json").read_text(encoding="utf-8"))
        expected = facts["files"][path.name]
        data = path.read_bytes()
    except (OSError, ValueError, KeyError) as exc:
        raise SpeechTestError(
            f"the speech test's {code} recording is missing ({exc}); get the "
            "code again (make update, or a new zip)"
        ) from exc
    if (
        len(data) != expected["size"]
        or hashlib.sha256(data).hexdigest() != expected["sha256"]
    ):
        raise SpeechTestError(
            f"{path.name} does not match PACK.json; get the code again"
        )
    return path


def key(config: Config) -> str:
    """What decides whether the test must run again: the environments' pins
    (comments ignored, as scripts/paths.sh lock_hash does) and the model
    settings. Not the code version: an ordinary update keeps the models."""
    digest = hashlib.sha256()
    # This machine's locks: the Mac's (<env>.lock.txt) or the VM's
    # (<env>.linux.lock.txt), so a change to the other's never costs a test.
    linux = sys.platform != "darwin"
    locks = [
        path
        for path in sorted((REPO / "requirements").glob("*.lock.txt"))
        if path.name.endswith(".linux.lock.txt") == linux
    ]
    for path in locks + [REPO / "requirements" / "pipeline.in"]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                digest.update(line.encode() + b"\n")
    tr = config.transcription
    for value in (tr.model, tr.compute_type, tr.whisper_engine, tr.whisper_precision):
        digest.update(str(value).encode() + b"\n")
    return digest.hexdigest()[:16]


def _transcribe(config: Config, audio: Path, work: Path, engine_name: str, lid, pcm):
    tr = config.transcription
    return transcribe.run(
        audio,
        work,
        model=tr.model,
        compute_type=tr.compute_type,
        batch_size=tr.batch_size,
        threads=tr.threads,
        language=tr.language,
        diarize=tr.diarize,
        diarize_device=tr.diarize_device,
        chunk_size=tr.chunk_size,
        min_speakers=tr.min_speakers,
        max_speakers=tr.max_speakers,
        languages_without_alignment=tr.languages_without_alignment,
        engine=engine_name,
        precision=tr.whisper_precision,
        omni_model=tr.omnilingual_model,
        omni_precision=tr.omnilingual_precision,
        detected_language=lid.language if lid else None,
        allow_fallback=engine_name != "whisperx",
        pcm=pcm,
    )


def check_language(config: Config, code: str, work: Path) -> dict:
    """One language through the whole chain. Raises on what would stop a
    real recording (a model that cannot be downloaded, a crash); what a run
    would only note (an uncertain language check, a fallback) is returned."""
    work.mkdir(parents=True, exist_ok=True)
    audio = work / f"speech-test-{code}.flac"
    shutil.copyfile(recording(code), audio)
    tr = config.transcription
    pcm = transcribe.pcm_copy(audio, work)
    lid = language_id.run(audio, work, pcm=pcm)
    planned = engines.plan(lid.language, tr.engines, tr.whisper_engine, None)
    engine = engines.choose(
        planned,
        tr.model,
        tr.compute_type,
        tr.whisper_engine,
        tr.whisper_precision,
        tr.omnilingual_model,
        tr.omnilingual_precision,
    )
    result = _transcribe(config, audio, work, engine.name, lid, pcm)
    docx_export.write(
        result.json_path,
        work / f"speech-test-{code}.docx",
        provenance={"source_file": audio.name, "model": tr.model},
    )
    notes = []
    if lid.error:
        notes.append(f"language check could not run: {lid.error}")
    elif lid.language != code:
        notes.append(f"language check said {lid.verdict}, not {code}")
    if result.engine_fallback:
        notes.append(f"the GPU engine fell back: {result.engine_fallback}")
    if not result.n_segments:
        raise SpeechTestError(f"{code}: no speech was recognized in the test audio")
    # English and German have word timing and speakers in every real run; a
    # run would lose them without a word, so the test fails here (2026-10-29:
    # behind a proxy, NLTK refused to fetch alignment's sentence splitter and
    # word timing was only noted as missing).
    if not result.aligned and code not in (tr.languages_without_alignment or []):
        raise SpeechTestError(
            f"{code}: no word timing: {result.fallback_reason or 'unknown'}"
        )
    if tr.diarize and not result.diarized:
        raise SpeechTestError(
            f"{code}: no speaker detection: {result.fallback_reason or 'unknown'}"
        )
    return {
        "language": code,
        "detected": lid.verdict,
        "engine": result.engine,
        "aligned": result.aligned,
        "diarized": result.diarized,
        "notes": notes,
    }


def run(config: Config, force: bool = False, out=print) -> bool:
    """The whole test. True when it passed (or had passed for these
    settings); the outcome is recorded in state/speech-test.json."""
    state = home_dir() / "state" / STATE_NAME
    current = key(config)
    try:
        earlier = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        earlier = {}
    if not force and earlier.get("passed") and earlier.get("key") == current:
        out(
            f"  ok    speech test passed on {earlier.get('tested_at', '?')[:10]}: "
            "English and German ready (make warmup FORCE=1 runs it again)"
        )
        return True

    record = {
        "key": current,
        "tested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "languages": [],
        "passed": False,
    }
    cache = home_dir() / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=cache, prefix="speech-test-") as tmp:
            work = Path(tmp)
            for code in LANGUAGES:
                out(
                    f"  ...   {code}: recognizing, aligning, speakers "
                    "(the first time downloads the models)"
                )
                outcome = check_language(config, code, work / code)
                record["languages"].append(outcome)
                out(
                    f"  ok    {code}: {outcome['engine']}, word timing "
                    f"{'yes' if outcome['aligned'] else 'no'}, speakers "
                    f"{'yes' if outcome['diarized'] else 'no'}"
                )
                for note in outcome["notes"]:
                    out(f"  note  {code}: {note}")
        record["passed"] = True
    except (SpeechTestError, transcribe.TranscriptionError) as exc:
        record["error"] = str(exc)
        out(f"  FAIL  speech test: {exc}")
    finally:
        language_id.close()
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record["passed"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="audio_to_insight.warmup")
    p.add_argument("--force", action="store_true", help="run even if it passed")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="        %(message)s")
    return 0 if run(Config.load(), force=args.force) else 1


if __name__ == "__main__":
    sys.exit(main())

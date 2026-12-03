"""One machine for the tests that run make demo's whole chain (test_demo,
test_variants): its own system folder, the real rclone on a real folder,
no run of language ID, and the speech engines stood in for by the two
readings' known words (no models here). What a test needs beyond that (a
key, a model) it sets itself."""

from __future__ import annotations

import json
from pathlib import Path

from test_local_folder import RCLONE

from audio_to_insight import language_id, nextcloud, platforms, transcribe

SAID = {
    "en": [("SPEAKER_00", 0.0, 3.0, "I have 3 children at home now")],
    "de": [("SPEAKER_00", 0.0, 3.0, "Ich habe jetzt drei Kinder zu Hause")],
}
KEYS = ("DKFZ_API_KEY", "BLABLADOR_API_KEY", "AUDIO_TO_INSIGHT_LOCAL_MODEL")


def prepare(tmp_path: Path, monkeypatch) -> Path:
    """The machine's system folder, with no service chosen and no key."""
    home = tmp_path / "home"
    (home / "state").mkdir(parents=True)
    monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(home))
    monkeypatch.setenv("AUDIO_TO_INSIGHT_WORK", "")  # restored after the test
    monkeypatch.delenv("AUDIO_TO_INSIGHT_CONFIG", raising=False)
    for variable in KEYS:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(nextcloud, "RCLONE", RCLONE)
    monkeypatch.setattr(nextcloud, "COMMON_FLAGS", ["--config", "unused"])
    monkeypatch.setattr(nextcloud, "_READ_ONLY", set())
    monkeypatch.setattr(nextcloud, "LOCK_SETTLE_SECONDS", 0)
    monkeypatch.setattr(language_id, "lid_python", lambda: tmp_path / "none")

    def speech(audio, out, **kwargs):
        code = audio.stem.split(".")[0]
        segments = [
            {"speaker": s, "start": a, "end": b, "text": t} for s, a, b, t in SAID[code]
        ]
        json_path = out / f"{audio.stem}.json"
        json_path.write_text(json.dumps({"language": code, "segments": segments}))
        gpu = platforms.apple_gpu()
        return transcribe.TranscriptionResult(
            json_path=json_path,
            output_dir=out,
            language=code,
            diarized=True,
            aligned=True,
            n_segments=1,
            n_speakers=1,
            audio_seconds=45.0,
            wall_seconds=1.0,
            engine="whispermlx" if gpu else "whisperx",
            engine_device="mps" if gpu else "cpu",
        )

    monkeypatch.setattr(transcribe, "run", speech)
    return home

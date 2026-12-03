"""The staged runner's logic, against a stand-in for whisperx and torch.

The real models cannot run in a test. What can be tested: the stages run in
order, a failing alignment or diarization keeps the transcript, checkpoints
let a resumed run skip the transcription, and the stage report is written.
"""

import json
import sys
import types

import pytest

from audio_to_insight import whisperx_runner as runner


class Fake:
    def __init__(self, align_fails=False, diarize_fails=False):
        self.calls = []
        self.align_fails = align_fails
        self.diarize_fails = diarize_fails


@pytest.fixture
def fake(monkeypatch):
    state = Fake()

    wx = types.ModuleType("whisperx")
    wx.setup_logging = lambda level: None
    wx.load_audio = lambda path: "AUDIO"

    class Model:
        def transcribe(self, audio, batch_size, chunk_size, print_progress, verbose):
            state.calls.append("transcribe")
            state.chunk_size = chunk_size
            return {
                "language": "ar",
                "segments": getattr(
                    state, "segments", [{"start": 0, "end": 1, "text": "x"}]
                ),
            }

    def load_model(*a, **k):
        state.calls.append("load_model")
        return Model()

    def load_align_model(language, device):
        state.calls.append(f"load_align_model:{language}")
        if state.align_fails:
            raise ValueError(f"No default align-model for language: {language}")
        return "ALIGN", {"language": language}

    def align(segments, model, meta, audio, device, print_progress):
        state.calls.append("align")
        return {"segments": [dict(s, words=[]) for s in segments]}

    def assign_word_speakers(speakers, result):
        state.calls.append("assign")
        return {"segments": [dict(s, speaker="SPEAKER_00") for s in result["segments"]]}

    wx.load_model = load_model
    wx.load_align_model = load_align_model
    wx.align = align
    wx.assign_word_speakers = assign_word_speakers

    utils = types.ModuleType("whisperx.utils")

    def get_writer(fmt, out_dir):
        def write(result, audio_path, options):
            state.calls.append("write")
            name = audio_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            with open(f"{out_dir}/{name}.json", "w", encoding="utf-8") as fh:
                json.dump(result, fh)

        return write

    utils.get_writer = get_writer

    diarize = types.ModuleType("whisperx.diarize")

    class DiarizationPipeline:
        def __init__(self, model_name, token, device):
            state.calls.append(f"diarize_model:{device}")
            if state.diarize_fails or device in getattr(state, "broken_devices", ()):
                raise RuntimeError("401: accept the model's terms")

        def __call__(self, audio, min_speakers, max_speakers):
            state.calls.append("diarize")
            return "SPEAKERS"

    diarize.DiarizationPipeline = DiarizationPipeline

    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: state.calls.append(f"threads:{n}")

    for name, module in {
        "whisperx": wx,
        "whisperx.utils": utils,
        "whisperx.diarize": diarize,
        "torch": torch,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state


def _run(tmp_path, *extra):
    (tmp_path / "rec.m4a").write_bytes(b"audio")
    out = tmp_path / "out"
    code = runner.main([str(tmp_path / "rec.m4a"), str(out), "--diarize", *extra])
    report = json.loads((out / runner.STAGES_FILE).read_text())
    return code, out, report


def test_all_stages_in_order_and_report(fake, tmp_path):
    code, out, report = _run(tmp_path)
    assert code == 0
    assert fake.calls == [
        "load_model",
        "transcribe",
        "load_align_model:ar",  # the detected language, not "en"
        "align",
        "diarize_model:cpu",
        "diarize",
        "assign",
        "write",
    ]
    assert report["aligned"] and report["diarized"]
    assert set(report["stage_seconds"]) == {"transcription", "alignment", "diarization"}
    assert report["peak_rss_mb"] > 0
    assert "whisperx" in report["versions"]
    written = json.loads((out / "rec.json").read_text())
    assert written["language"] == "ar"  # the CLI would have written "en"
    # Checkpoints are removed after success.
    assert not (out / runner.ASR_CHECKPOINT).exists()


def test_failed_alignment_keeps_the_transcript(fake, tmp_path):
    fake.align_fails = True
    code, _out, report = _run(tmp_path)
    assert code == 0
    assert not report["aligned"] and report["diarized"]
    assert any("word alignment skipped" in s for s in report["skipped"])
    assert fake.calls.count("transcribe") == 1


def test_failed_diarization_keeps_the_transcript(fake, tmp_path):
    fake.diarize_fails = True
    code, _out, report = _run(tmp_path)
    assert code == 0
    assert report["aligned"] and not report["diarized"]
    assert any("accept the model's terms" in s for s in report["skipped"])


def _checkpoint(tmp_path, audio_bytes=b"audio", language="de"):
    audio = tmp_path / "rec.m4a"
    audio.write_bytes(b"audio")
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    other = tmp_path / "other.m4a"
    other.write_bytes(audio_bytes)
    key = {
        "audio": runner.fingerprint(str(other)),
        "model": "large-v3",
        "compute_type": "float32",
        "language": None,
    }
    result = {"language": language, "segments": [{"start": 0, "end": 1, "text": "y"}]}
    (out / runner.ASR_CHECKPOINT).write_text(json.dumps({"key": key, "result": result}))
    return audio, out


def test_resume_reuses_a_transcription_of_the_same_audio(fake, tmp_path):
    audio, out = _checkpoint(tmp_path)
    runner.main([str(audio), str(out), "--resume"])
    assert "transcribe" not in fake.calls and "load_model" not in fake.calls
    assert "load_align_model:de" in fake.calls
    report = json.loads((out / runner.STAGES_FILE).read_text())
    assert report["reused_stages"] == ["transcription"]
    assert "transcription" not in report["stage_seconds"]


def test_checkpoint_of_different_audio_is_ignored(fake, tmp_path):
    audio, out = _checkpoint(tmp_path, audio_bytes=b"another recording")
    runner.main([str(audio), str(out), "--resume"])
    assert "transcribe" in fake.calls
    report = json.loads((out / runner.STAGES_FILE).read_text())
    assert report["reused_stages"] == []


def test_checkpoint_of_other_settings_is_ignored(fake, tmp_path):
    audio, out = _checkpoint(tmp_path)
    runner.main([str(audio), str(out), "--resume", "--model", "large-v2"])
    assert "transcribe" in fake.calls


def test_no_align_and_mps_device(fake, tmp_path):
    _code, _out, report = _run(tmp_path, "--no-align", "--diarize-device", "mps")
    assert not any(c.startswith("load_align_model") for c in fake.calls)
    assert "diarize_model:mps" in fake.calls
    assert report["diarize_device"] == "mps"


def test_threads_only_when_set(fake, tmp_path):
    _run(tmp_path)
    assert not any(c.startswith("threads:") for c in fake.calls)
    fake.calls.clear()
    _run(tmp_path, "--threads", "6")
    assert "threads:6" in fake.calls


def test_mps_failure_falls_back_to_cpu(fake, tmp_path):
    fake.broken_devices = ("mps",)
    _code, _out, report = _run(tmp_path, "--diarize-device", "mps")
    assert report["diarized"]
    assert report["diarize_device"] == "cpu"
    assert fake.calls.index("diarize_model:mps") < fake.calls.index("diarize_model:cpu")


class TestCutOff:
    """Whisper's 448-token text limit cuts long chunks short (Georgian)."""

    def test_broken_character_at_the_end_is_cut_off(self):
        assert runner.is_cut_off("\u10d2\u10d0\u10db\ufffd")
        assert runner.is_cut_off("text \ufffd  ")
        assert not runner.is_cut_off("a complete sentence.")

    def test_token_count_at_the_limit_is_cut_off(self):
        count = len  # one token per character, for the test
        assert runner.is_cut_off("x" * runner.CUT_OFF_TOKENS, count)
        assert not runner.is_cut_off("x" * 100, count)

    def test_a_failing_tokenizer_never_fails_the_run(self):
        def broken(text):
            raise RuntimeError("tokenizer")

        assert not runner.is_cut_off("text", broken)

    def test_counted_reported_and_kept_out_of_the_json(self, fake, tmp_path):
        fake.segments = [
            {"start": 0, "end": 30, "text": "\u10d2\u10d0\ufffd"},
            {"start": 30, "end": 40, "text": "fine."},
        ]
        code, out, report = _run(tmp_path, "--chunk-size", "10")
        assert code == 0
        assert fake.chunk_size == 10
        assert report["chunk_size"] == 10
        assert report["asr_segments"] == 2
        assert report["cut_off_segments"] == 1
        written = json.loads((out / "rec.json").read_text())
        assert "_asr_counts" not in written

    def _checkpoint(self, tmp_path, **key_extra):
        audio = tmp_path / "rec.m4a"
        audio.write_bytes(b"audio")
        out = tmp_path / "out"
        out.mkdir()
        key = {
            "audio": runner.fingerprint(str(audio)),
            "model": "large-v3",
            "compute_type": "float32",
            "language": None,
            **key_extra,
        }
        result = {
            "language": "ka",
            "segments": [{"start": 0, "end": 1, "text": "x"}],
            "_asr_counts": {"segments": 9, "cut_off": 5},
        }
        runner._save_checkpoint(out / runner.ASR_CHECKPOINT, key, result)

    def test_counts_come_from_a_reused_checkpoint(self, fake, tmp_path):
        self._checkpoint(tmp_path)
        _code, out, report = _run(tmp_path, "--resume")
        assert "transcribe" not in fake.calls
        assert report["reused_stages"][0] == "transcription"
        assert (report["asr_segments"], report["cut_off_segments"]) == (9, 5)
        assert "_asr_counts" not in json.loads((out / "rec.json").read_text())

    def test_a_different_chunk_size_never_reuses_a_checkpoint(self, fake, tmp_path):
        self._checkpoint(tmp_path)  # made with the default 30 s
        _run(tmp_path, "--resume", "--chunk-size", "10")
        assert "transcribe" in fake.calls

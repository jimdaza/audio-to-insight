"""No usage reports, ever, and no data at all once a model is on the Mac
(CLAUDE.md, hard rule 7; docs/EGRESS-AUDIT.md).

Found 2026-10-26: pyannote.audio 4 reported every model load, audio
length and speaker count to otel.pyannote.ai by default. These tests keep
every off switch in place, refuse pyannote's cloud pipelines, keep model
loading offline (online only to fetch a model that is missing), and fail
when any environment gains a package version nobody has checked.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest
from test_language_id import AGREED, _audio, _fake_lid

from audio_to_insight import (
    language_id,
    lid_runner,
    modelpack,
    transcribe,
    whisperx_runner,
)

REPO = Path(__file__).resolve().parent.parent
PYTHON_FILES = [
    "src/audio_to_insight/whisperx_runner.py",
    "src/audio_to_insight/mlx_runner.py",
    "src/audio_to_insight/omni_runner.py",
    "src/audio_to_insight/lid_runner.py",
    "src/audio_to_insight/__main__.py",
    "lab/asr_trial/trial.py",
    "lab/asr_trial/lid.py",
]
SHELL_FILES = [
    "scripts/native.sh",
    "scripts/container.sh",
    "lab/asr_trial.sh",
    "install.sh",
]
LOCKS = [
    "requirements/pipeline.lock.txt",
    "requirements/lid.lock.txt",
    "requirements/whispermlx.lock.txt",
    "requirements/omnilingual.lock.txt",
    # The Linux VM's image (vm/Dockerfile).
    "requirements/pipeline.linux.lock.txt",
    "requirements/lid.linux.lock.txt",
    "requirements/omnilingual.linux.lock.txt",
    "requirements/build.linux.lock.txt",
    *sorted(
        str(p.relative_to(REPO)) for p in (REPO / "lab/asr_trial").glob("*.lock.txt")
    ),
]
# Libraries that have no business in a Python process of this pipeline.
HEAVY = re.compile(
    r"^\s*(import|from) (torch|whisperx|whispermlx|mlx|pyannote|speechbrain|"
    r"faster_whisper|transformers|huggingface_hub|fairseq2|omnilingual_asr|nemo)\b",
    re.MULTILINE,
)


def _shell_exports() -> dict[str, str]:
    text = (REPO / "scripts/privacy_env.sh").read_text()
    return dict(re.findall(r"^export (\w+)=(\S+)", text, re.MULTILINE))


def _privacy_env(path: str) -> dict[str, str]:
    tree = ast.parse((REPO / path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "PRIVACY_ENV" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{path} has no PRIVACY_ENV")


@pytest.mark.parametrize("path", PYTHON_FILES)
def test_every_process_switches_reports_off_before_any_library(path):
    shell = _shell_exports()
    shell.pop("HOMEBREW_NO_ANALYTICS")  # Homebrew is never run from Python
    assert _privacy_env(path) == shell
    text = (REPO / path).read_text()
    assert 'os.environ.pop("PYANNOTEAI_API_KEY", None)' in text
    applied = text.index("os.environ.update(PRIVACY_ENV)")
    first = HEAVY.search(text)
    assert first is None or applied < first.start(), path


@pytest.mark.parametrize("path", SHELL_FILES)
def test_every_script_sources_the_off_switches(path):
    assert "/scripts/privacy_env.sh" in (REPO / path).read_text()


def test_the_switches_name_every_known_reporter():
    shell = _shell_exports()
    assert shell["PYANNOTE_METRICS_ENABLED"] == "false"
    assert shell["OTEL_SDK_DISABLED"] == "true"
    assert shell["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert shell["HOMEBREW_NO_ANALYTICS"] == "1"
    assert "unset PYANNOTEAI_API_KEY" in (REPO / "scripts/privacy_env.sh").read_text()
    assert "export HOMEBREW_NO_ANALYTICS := 1" in (REPO / "Makefile").read_text()


def _pins(path: str) -> set[str]:
    found = set()
    for line in (REPO / path).read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", line)
        if m:
            found.add(f"{m.group(1).lower().replace('_', '-')}=={m.group(2)}")
    return found


def test_every_package_version_was_checked_for_network_use():
    """A new package, or a new version of one (pyannote 3 to 4 brought the
    telemetry), fails here until someone has checked it for network code
    and added it to docs/egress-audited.txt (method: docs/EGRESS-AUDIT.md)."""
    audited = {
        line.strip()
        for line in (REPO / "docs/egress-audited.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    unchecked = sorted(set().union(*(_pins(p) for p in LOCKS)) - audited)
    assert not unchecked, (
        "Not checked for telemetry or network use yet (docs/EGRESS-AUDIT.md): "
        + ", ".join(unchecked)
    )


class _Cloud:
    pass


def test_pyannotes_cloud_pipeline_is_refused():
    _Cloud.__module__ = "pyannote.audio.pipelines.pyannoteai.sdk"
    with pytest.raises(whisperx_runner.CloudPipelineRefused):
        whisperx_runner.refuse_cloud_pipeline(_Cloud())
    whisperx_runner.refuse_cloud_pipeline(object())  # a local pipeline passes


def test_a_model_pack_naming_the_cloud_is_never_used(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("pipeline:\n  name: pyannote.audio.pipelines.pyannoteai.SDK\n")
    assert modelpack._names_cloud(config)
    config.write_text(
        "pipeline:\n  name: pyannote.audio.pipelines.SpeakerDiarization\n"
    )
    assert not modelpack._names_cloud(config)


class LocalEntryNotFoundError(Exception):
    pass


@pytest.mark.parametrize("check", [whisperx_runner, lid_runner], ids=["wr", "lid"])
def test_a_missing_model_is_told_apart(check, monkeypatch):
    try:
        try:
            raise LocalEntryNotFoundError("not in the cache")
        except LocalEntryNotFoundError as inner:
            raise OSError("could not load the alignment model") from inner
    except OSError as exc:
        error = exc
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert not check.missing_offline(error)  # online: an ordinary failure
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert check.missing_offline(error)
    assert not check.missing_offline(ValueError("bad audio"))
    assert check.MISSING_MODEL_EXIT == transcribe.MISSING_MODEL_EXIT


def test_the_runner_reports_a_missing_model_with_its_exit_code(monkeypatch, capsys):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def main(argv):
        raise LocalEntryNotFoundError("Systran/faster-whisper-large-v3")

    assert whisperx_runner.run_guarded(main) == whisperx_runner.MISSING_MODEL_EXIT
    assert "MISSING-MODEL" in capsys.readouterr().out


def test_runners_load_offline_and_go_online_only_to_fetch(tmp_path):
    """A stand-in runner that 'needs' a model: missing while offline (exit
    7), fetched online, then found offline from then on."""
    marker = tmp_path / "model-on-disk"
    seen = tmp_path / "seen"
    script = (
        "import os, sys, pathlib\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        f"open({str(seen)!r}, 'a').write(os.environ.get('HF_HUB_OFFLINE', 'online') + '\\n')\n"
        "if os.environ.get('HF_HUB_OFFLINE') == '1' and not m.exists():\n"
        "    print('MISSING-MODEL x'); sys.exit(7)\n"
        "m.write_text('x')\n"
    )
    cmd = [sys.executable, "-c", script]
    assert transcribe._invoke(cmd, timeout=60)[0]
    assert seen.read_text().split() == ["1", "online"]  # fetched once
    assert transcribe._invoke(cmd, timeout=60)[0]
    assert seen.read_text().split() == ["1", "online", "1"]  # then offline only


def test_a_blocked_download_says_to_try_another_network():
    """DKFZ's Dienst network blocked downloads (owner, 2026-10-28): when the
    one online try fails too, the message says what to do."""
    script = "import sys\nprint('MISSING-MODEL x'); sys.exit(7)\n"
    ok, message, _ = transcribe._invoke([sys.executable, "-c", script], timeout=60)
    assert not ok
    assert "another network" in message and "Dienst" in message


def test_setup_says_to_try_another_network_when_a_download_fails():
    native = (Path(__file__).resolve().parent.parent / "scripts/native.sh").read_text()
    # Two environments' venv and package installs, and rclone's two downloads.
    assert native.count("|| download_failed") == 6
    assert '|| die "rclone download failed"' not in native
    assert "another network" in native


def test_language_id_fetches_a_missing_model_once(tmp_path, monkeypatch):
    _fake_lid(
        monkeypatch,
        "import os\n"
        "if os.environ.get('HF_HUB_OFFLINE') == '1': sys.exit(7)\n"
        f"open(sys.argv[4], 'w').write({json.dumps(json.dumps(AGREED))})",
    )
    found = language_id.run(_audio(tmp_path), tmp_path)
    assert found.language == "ka" and found.error is None


def test_a_half_downloaded_model_is_fetched_again(monkeypatch):
    """2026-10-29, in the VM's image: a full disk cut Whisper's 3 GB
    download; the folder was there without model.bin, and offline it failed
    as an ordinary error, so it would never have been fetched again."""
    from audio_to_insight import lid_runner, whisperx_runner

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cut_off = RuntimeError(
        "Unable to open file 'model.bin' in model '/srv/audio-to-insight/system/"
        "models/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/x'"
    )
    assert whisperx_runner.missing_offline(cut_off)
    assert lid_runner.missing_offline(cut_off)
    assert not whisperx_runner.missing_offline(RuntimeError("out of memory"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert not whisperx_runner.missing_offline(cut_off)  # online: a real error

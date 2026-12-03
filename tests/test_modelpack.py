"""The speaker model pack (owner's decision, 2026-10-26): pyannote's
diarization model packed once from the owner's cache, so colleagues need no
Hugging Face token; every Mac runs the same revision.

"""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from audio_to_insight import bench, config, modelpack, transcribe

COMMIT = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
REPO = Path(__file__).resolve().parent.parent


def _cache(tmp_path) -> Path:
    """A Hugging Face cache as huggingface_hub leaves it: blobs, and a
    snapshot made of symlinks to them."""
    hf_home = tmp_path / "hf"
    repo = hf_home / "hub" / "models--pyannote--speaker-diarization-community-1"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(COMMIT)
    blobs = repo / "blobs"
    blobs.mkdir()
    snap = repo / "snapshots" / COMMIT
    for rel, data in {
        "config.yaml": b"pipeline:\n  name: x\n",
        "segmentation/pytorch_model.bin": b"seg" * 100,
        "embedding/pytorch_model.bin": b"emb" * 100,
        "plda/plda.npz": b"plda",
        ".gitattributes": b"*.bin lfs",
    }.items():
        blob = blobs / rel.replace("/", "_")
        blob.write_bytes(data)
        (snap / rel).parent.mkdir(parents=True, exist_ok=True)
        (snap / rel).symlink_to(blob)
    return hf_home


def _packed(tmp_path) -> Path:
    out = tmp_path / "code" / "model-pack"
    out.parent.mkdir()
    modelpack.make(out, _cache(tmp_path), zip_dir=tmp_path / "Desktop")
    return out


def test_make_packs_the_cached_revision_with_credit(tmp_path):
    out = _packed(tmp_path)
    folder = out / modelpack.NAME
    manifest = json.loads((folder / modelpack.MANIFEST).read_text())
    assert manifest["revision"] == COMMIT and manifest["license"] == "CC-BY-4.0"
    assert set(manifest["files"]) == {
        "config.yaml",
        "segmentation/pytorch_model.bin",
        "embedding/pytorch_model.bin",
        "plda/plda.npz",
    }
    # Real files, not the cache's symlinks; the credit beside them.
    assert not (folder / "config.yaml").is_symlink()
    assert "CC-BY-4.0" in (folder / modelpack.NOTICE).read_text()
    (archive,) = (tmp_path / "Desktop").glob("*.zip")
    assert COMMIT[:12] in archive.name
    names = zipfile.ZipFile(archive).namelist()
    assert f"model-pack/{modelpack.NAME}/PACK.json" in names


def test_install_and_the_runner_loads_from_the_folder(tmp_path):
    out = _packed(tmp_path)
    models = tmp_path / "home" / "models"
    assert modelpack.diarize_model(models) == modelpack.HUB_ID  # not yet
    modelpack.install(out, models)
    assert modelpack.diarize_model(models) == str(modelpack.installed_dir(models))
    assert modelpack.describe(models).endswith(f"@{COMMIT[:12]} (model pack)")
    assert modelpack.install(out, models)["revision"] == COMMIT  # again: no-op


def test_a_damaged_pack_is_refused(tmp_path):
    out = _packed(tmp_path)
    target = out / modelpack.NAME / "embedding" / "pytorch_model.bin"
    target.write_bytes(b"x" * target.stat().st_size)  # same size, other bytes
    with pytest.raises(modelpack.PackError):
        modelpack.install(out, tmp_path / "models")
    assert modelpack.installed(tmp_path / "models") is None


def test_a_missing_file_makes_it_not_installed(tmp_path):
    out = _packed(tmp_path)
    models = tmp_path / "models"
    modelpack.install(out, models)
    (modelpack.installed_dir(models) / "plda" / "plda.npz").unlink()
    assert modelpack.diarize_model(models) == modelpack.HUB_ID


def test_no_cache_and_no_token_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(modelpack.PackError, match="HF_TOKEN"):
        modelpack.make(tmp_path / "model-pack", tmp_path / "empty")


def _home_with_pack(tmp_path, monkeypatch):
    home = Path(str(config.home_dir()))
    modelpack.install(_packed(tmp_path), home / "models")
    return home


def test_the_run_passes_the_pack_and_needs_no_token(tmp_path, monkeypatch):
    home = _home_with_pack(tmp_path, monkeypatch)
    cmd = transcribe._build_command(
        tmp_path / "a.m4a",
        tmp_path / "out",
        model="large-v3",
        compute_type="float32",
        batch_size=8,
        language=None,
        threads=None,
        diarize=True,
        no_align=False,
        min_speakers=None,
        max_speakers=None,
    )
    assert cmd[cmd.index("--diarize-model") + 1] == str(
        modelpack.installed_dir(home / "models")
    )
    row = bench.record(
        tmp_path / "bench.jsonl",
        source_file="ID1/R.m4a",
        participant_id="ID1",
        audio_seconds=1.0,
        wall_seconds=1.0,
        stage_seconds={},
        model="large-v3",
        compute_type="float32",
        batch_size=8,
        language="de",
        diarized=True,
        aligned=True,
        n_segments=1,
        n_speakers=1,
    )
    assert row["diarize_model"].endswith("(model pack)")
    assert (
        bench.models_on_disk(home / "models")[f"{modelpack.HUB_ID} (model pack)"]
        == COMMIT[:12]
    )


def test_the_token_script_skips_with_the_pack(tmp_path, monkeypatch):
    home = _home_with_pack(tmp_path, monkeypatch)
    work = tmp_path / "w"
    work.mkdir()
    (work / ".env").write_text("HF_TOKEN=\n")
    script = REPO / "scripts" / "ensure_hf_token.sh"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    with_pack = subprocess.run(
        ["bash", str(script)],
        cwd=work,
        env={**env, "A2I_MODELS": str(home / "models")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert with_pack.returncode == 0
    without = subprocess.run(
        ["bash", str(script)],
        cwd=work,
        env={**env, "A2I_MODELS": str(tmp_path / "none")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert without.returncode == 1 and "HF_TOKEN is missing" in without.stdout


# -- the pack kept in git (owner, 2026-10-26) -----------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_a_pack_in_the_repository_is_unmodified():
    folder = REPO_ROOT / modelpack.PACK_DIR / modelpack.NAME
    if not (folder / modelpack.MANIFEST).exists():
        pytest.skip("no speaker model pack committed yet (make model-pack)")
    assert modelpack.read(folder, verify=True), "a file differs from PACK.json"
    assert (folder / modelpack.NOTICE).is_file()  # the credit


def test_nothing_changes_the_pack_on_commit():
    attributes = (REPO_ROOT / ".gitattributes").read_text()
    assert "model-pack/** -text" in attributes
    hooks = (REPO_ROOT / ".pre-commit-config.yaml").read_text()
    for hook in ("check-added-large-files", "end-of-file-fixer", "trailing-whitespace"):
        block = hooks.split(f"id: {hook}", 1)[1].split("- id:", 1)[0]
        assert "exclude: ^model-pack/" in block, hook
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", f"model-pack/{modelpack.NAME}/PACK.json"],
        cwd=REPO_ROOT,
        check=False,
    )
    assert ignored.returncode == 1  # 1: not ignored

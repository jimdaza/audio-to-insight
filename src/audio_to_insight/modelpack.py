"""The speaker model pack: pyannote's diarization model, packed once, so no
one else needs a Hugging Face token (owner's decision, 2026-10-26).

pyannote/speaker-diarization-community-1 is gated on Hugging Face: a token
is only the proof that its terms were accepted before downloading. Its
licence (CC-BY-4.0) allows passing it on with credit, as noScribe and others
do, and once the files are on the Mac pyannote loads them from the folder
without any token or network access.

    make model-pack      the owner, once (with a token): packs the model at
                         the revision in this Mac's cache into model-pack/
                         in the code folder, which is then committed to git
    bash install.sh      on any Mac: the model-pack/ folder that came with
                         the code is checked and installed, and the token
                         question is skipped

The pack holds a manifest (PACK.json: model, revision, SHA-256 and size of
every file) and the credit (NOTICE.txt). Installed into
~/audio-to-insight/system/models/pyannote/<name>/. Every Mac then runs exactly the
same revision, recorded in each bench row (`diarize_model`).

    python -m audio_to_insight.modelpack make [--out DIR] [--zip-dir DIR]
    python -m audio_to_insight.modelpack install DIR
    python -m audio_to_insight.modelpack status [--verify]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

HUB_ID = "pyannote/speaker-diarization-community-1"
NAME = HUB_ID.split("/", 1)[1]
MANIFEST = "PACK.json"
NOTICE = "NOTICE.txt"
LICENSE = "CC-BY-4.0"
SOURCE = f"https://huggingface.co/{HUB_ID}"
PACK_DIR = "model-pack"  # in the code folder; ignored by git

NOTICE_TEXT = """\
pyannote speaker-diarization-community-1, revision {revision}
by pyannoteAI / Herve Bredin and contributors
Source: {source}
Licence: Creative Commons Attribution 4.0 International (CC-BY-4.0),
https://creativecommons.org/licenses/by/4.0/
Unmodified: the files of that revision, packed for audio-to-insight on
{packed}. The checksums of every file are in PACK.json.
"""


class PackError(Exception):
    pass


def home_models() -> Path:
    from audio_to_insight import config

    return config.home_dir() / "models"


def installed_dir(models: Path | None = None) -> Path:
    return (models or home_models()) / "pyannote" / NAME


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(folder: Path) -> list[Path]:
    """Every file of a model folder, but the pack's own two."""
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.name not in (MANIFEST, NOTICE)
        and not any(part.startswith(".") for part in p.relative_to(folder).parts)
    )


def read(folder: Path, verify: bool = False) -> dict[str, Any] | None:
    """The manifest of a pack folder if it is complete, else None. Sizes
    are always checked; `verify` also checks every SHA-256."""
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        files = manifest["files"]
        if manifest.get("model") != HUB_ID or "config.yaml" not in files:
            return None
        if _names_cloud(folder / "config.yaml"):
            return None
        for rel, facts in files.items():
            path = folder / rel
            if not path.is_file() or path.stat().st_size != facts["size"]:
                return None
            if verify and _sha256(path) != facts["sha256"]:
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return manifest


def _names_cloud(config_yaml: Path) -> bool:
    """Does the model's config name one of pyannote's cloud pipelines
    (pyannoteAI, which sends the audio to api.pyannote.ai)? Never packed,
    never loaded."""
    return "pyannoteai" in config_yaml.read_text(encoding="utf-8").lower()


def installed(models: Path | None = None) -> dict[str, Any] | None:
    return read(installed_dir(models))


def diarize_model(models: Path | None = None) -> str:
    """What the runner loads: the installed pack's folder, else the
    Hugging Face name (then a token is needed, as before)."""
    folder = installed_dir(models)
    return str(folder) if read(folder) else HUB_ID


def describe(models: Path | None = None) -> str:
    """For bench rows and the doctor: which diarization model, and from
    where."""
    manifest = installed(models)
    if manifest:
        return f"{HUB_ID}@{manifest['revision'][:12]} (model pack)"
    return f"{HUB_ID} (Hugging Face)"


def _snapshot(hf_home: Path) -> tuple[Path, str] | None:
    """The model's snapshot in a Hugging Face cache, and its commit."""
    repo = hf_home / "hub" / ("models--" + HUB_ID.replace("/", "--"))
    try:
        commit = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    folder = repo / "snapshots" / commit
    return (folder, commit) if (folder / "config.yaml").is_file() else None


def _download(hf_home: Path) -> tuple[Path, str]:
    """Fetch the model with this Mac's token, into its own cache."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise PackError(
            "The model is not in this Mac's cache and HF_TOKEN is not set: "
            "run make setup, or one make run with diarization, first."
        )
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(HUB_ID, cache_dir=hf_home / "hub", token=token))
    return folder, folder.name


def make(out: Path, hf_home: Path, zip_dir: Path | None = None) -> dict[str, Any]:
    """Pack the model at the revision in this Mac's cache into
    `out/<name>/`, and a zip of `out` into `zip_dir`. Returns the manifest."""
    found = _snapshot(hf_home) or _download(hf_home)
    snapshot, revision = found
    packed = dt.datetime.now(dt.timezone.utc).date().isoformat()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / NAME
        files: dict[str, dict[str, Any]] = {}
        for src in _files(snapshot):
            rel = src.relative_to(snapshot).as_posix()
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src.resolve(), dst)  # the cache holds symlinks
            files[rel] = {"size": dst.stat().st_size, "sha256": _sha256(dst)}
        if "config.yaml" not in files:
            raise PackError(f"{snapshot} has no config.yaml")
        if _names_cloud(target / "config.yaml"):
            raise PackError(
                f"revision {revision} names pyannote's cloud service: not packed"
            )
        manifest = {
            "model": HUB_ID,
            "revision": revision,
            "license": LICENSE,
            "source": SOURCE,
            "packed": packed,
            "files": files,
        }
        (target / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
        (target / NOTICE).write_text(
            NOTICE_TEXT.format(revision=revision, source=SOURCE, packed=packed)
        )
        final = out / NAME
        out.mkdir(parents=True, exist_ok=True)
        if final.exists():
            shutil.rmtree(final)
        shutil.move(str(target), str(final))
    if zip_dir is not None:
        zip_dir.mkdir(parents=True, exist_ok=True)
        archive = zip_dir / f"audio-to-insight-model-pack-{revision[:12]}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(final.rglob("*")):
                if path.is_file():
                    zf.write(path, Path(PACK_DIR) / path.relative_to(out))
        manifest["zip"] = str(archive)
    return manifest


def install(src: Path, models: Path | None = None) -> dict[str, Any]:
    """Check a pack folder (model-pack/, or the model folder inside it) and
    copy it into the models folder. The same revision already installed is
    left as it is."""
    folder = src / NAME if (src / NAME).is_dir() else src
    manifest = read(folder, verify=True)
    if not manifest:
        raise PackError(
            f"{folder} is not a complete model pack (a file is missing or "
            "damaged). Ask for the pack again."
        )
    current = installed(models)
    if current and current["revision"] == manifest["revision"]:
        return current
    target = installed_dir(models)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / NAME
        shutil.copytree(folder, staged)
        if not read(staged, verify=True):
            raise PackError(f"copying the pack to {target.parent} failed")
        old = Path(tmp) / "old"
        if target.exists():
            target.rename(old)
        staged.rename(target)
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="audio_to_insight.modelpack")
    sub = p.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make", help="pack the model from this Mac's cache")
    mk.add_argument("--out", type=Path, default=Path(PACK_DIR))
    mk.add_argument("--zip-dir", type=Path, default=None)
    ins = sub.add_parser("install", help="install a pack folder")
    ins.add_argument("src", type=Path)
    st = sub.add_parser("status", help="which diarization model a run uses")
    st.add_argument("--verify", action="store_true")
    args = p.parse_args(argv)
    try:
        if args.command == "make":
            hf_home = Path(os.environ.get("HF_HOME") or home_models() / "huggingface")
            manifest = make(args.out.resolve(), hf_home, args.zip_dir)
            print(
                f"Packed {HUB_ID} at revision {manifest['revision'][:12]} "
                f"({len(manifest['files'])} files) into {args.out / NAME}"
            )
            if manifest.get("zip"):
                print(f"Zip for a colleague: {manifest['zip']}")
            return 0
        if args.command == "install":
            manifest = install(args.src)
            print(f"Speaker model pack installed: revision {manifest['revision'][:12]}")
            return 0
        folder = installed_dir()
        if not read(folder, verify=args.verify):
            print("No speaker model pack installed: diarization needs HF_TOKEN.")
            return 1
        print(f"Speaker model pack: {describe()}")
        return 0
    except PackError as exc:
        print(f"Model pack: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

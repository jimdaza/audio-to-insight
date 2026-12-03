"""Create a ready-to-use project folder in Nextcloud, or in the projects
folder on this Mac when there is no Nextcloud: make new-project NAME=...

Owner's decision: setting up a project must be as easy as possible. One
command (also offered at the end of bash install.sh) creates the project folder
with the full layout, every README.txt and the marker, so the team only
copies recordings into Recordings/. The next run finds it on its own.

Safety:
  - Only a folder that does not exist yet is created. An existing folder
    without the marker is never touched: putting a marker into it would make
    the pipeline process a study that may not be ready for it.
  - An existing project (marker present) is left as it is; the next run
    creates any folder it lacks.
  - The new Recordings/ folder is created empty. Nothing is ever written
    inside a Recordings folder; its instructions go into the project's
    README.txt instead.
  - The marker is written last, so a folder whose creation failed half way is
    not yet a project.
"""

from __future__ import annotations

import logging

from audio_to_insight import layout, nextcloud

logger = logging.getLogger(__name__)


class ProjectNameError(ValueError):
    """The project name cannot be used as a Nextcloud folder path."""


def clean_name(name: str) -> str:
    """The folder path to create, relative to the account root. Subfolders
    are allowed ("Group folder/My study"); nothing that climbs out of it."""
    cleaned = "/".join(p.strip() for p in name.strip().strip("/").split("/"))
    parts = cleaned.split("/")
    if not cleaned or any(p in ("", ".", "..") for p in parts):
        raise ProjectNameError(f"not a usable project name: {name!r}")
    return cleaned


def create(config, name: str) -> int:
    try:
        name = clean_name(name)
    except ProjectNameError as exc:
        logger.error("%s", exc)
        return 2
    remote = config.nextcloud.remote
    nextcloud.use_password_from_env(remote)
    nextcloud.check_connection(remote)
    root = f"{remote}:{name}"
    # Projects in a folder on this Mac (make setup, option 2), or Nextcloud.
    local = nextcloud.local_folder(remote)
    place = f"the folder {local}" if local else "Nextcloud"

    try:
        existing = nextcloud.list_files(root)
    except nextcloud.NextcloudError as exc:
        logger.error(
            "Could not check whether %r exists; nothing was created: %s", name, exc
        )
        return 1
    if existing is not None:
        if layout.MARKER_NAME in existing:
            logger.info(
                "%r is already a project. Nothing was changed; the next run "
                "creates any folder it lacks.",
                name,
            )
            return 0
        logger.error(
            "A folder %r already exists in %s and is not a project. "
            "Nothing was changed. Choose another name, or, if this folder "
            "really should become a project, add the %s file to it by hand.",
            name,
            place,
            layout.MARKER_NAME,
        )
        return 1

    try:
        for rel in layout.all_dirs():
            nextcloud.make_dir(f"{root}/{rel}")
        nextcloud.write_text(f"{root}/{layout.README_NAME}", layout.root_readme())
        for rel, text in layout.READMES.items():
            if rel in ("", layout.FOLDERS["recordings"]):
                continue
            nextcloud.write_text(f"{root}/{rel}/{layout.README_NAME}", text)
        nextcloud.write_text(f"{root}/{layout.MARKER_NAME}", layout.MARKER_TEXT)
    except nextcloud.NextcloudError as exc:
        logger.error(
            "Creating %r stopped part way: %s\nIt is not a project yet (no "
            "marker). Delete the half-made folder in %s, then run the same "
            "command again.",
            name,
            exc,
            place,
        )
        return 1

    if local:
        logger.info(
            "Created the project %r in %s.\n"
            "  Next:\n"
            "  1. Copy the interview audio into %s/Recordings/, one folder per\n"
            "     participant study ID (e.g. Recordings/ID1/REC001.m4a).\n"
            "  2. make dry-run, then make run.",
            name,
            place,
            f"{local}/{name}",
        )
        return 0
    logger.info(
        "Created the project %r in Nextcloud.\n"
        "  Next:\n"
        "  1. Copy the interview audio into %s/Recordings/, one folder per\n"
        "     participant study ID (e.g. Recordings/ID1/REC001.m4a).\n"
        "  2. Share the folder %s with the team in Nextcloud.\n"
        "  3. make dry-run, then make run.",
        name,
        name,
        name,
    )
    return 0

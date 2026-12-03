"""The Nextcloud address setup suggests (scripts/nextcloud_server.sh): an
earlier setup's .env first, else the address a zip from make bundle brought
(config/nextcloud-server), else A2I_NEXTCLOUD_SERVER. Only https addresses,
cut back to the server itself."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "nextcloud_server.sh"


def _suggest(folder: Path, **env) -> str:
    return subprocess.run(
        ["bash", str(SCRIPT), str(folder)],
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_nothing_known_suggests_nothing(tmp_path):
    assert _suggest(tmp_path) == ""


@pytest.mark.parametrize(
    "line",
    [
        "NEXTCLOUD_URL=https://nc.example.org/remote.php/dav/files/u1",
        "NEXTCLOUD_URL='https://nc.example.org/remote.php/dav/files/u1/'",
        'NEXTCLOUD_URL="https://nc.example.org/"',
    ],
)
def test_an_earlier_setup_comes_first(tmp_path, line):
    (tmp_path / ".env").write_text(f"HF_TOKEN=x\n{line}\n")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "nextcloud-server").write_text("https://other.org\n")
    assert _suggest(tmp_path) == "https://nc.example.org"


def test_the_bundled_address(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "nextcloud-server").write_text(
        "https://nc.example.org/index.php/apps/files/\n"
    )
    assert _suggest(tmp_path, A2I_NEXTCLOUD_SERVER="https://x.org") == (
        "https://nc.example.org"
    )


def test_the_environment_last(tmp_path):
    assert _suggest(tmp_path, A2I_NEXTCLOUD_SERVER="https://x.org/") == "https://x.org"


def test_a_plain_http_address_is_never_suggested(tmp_path):
    (tmp_path / ".env").write_text("NEXTCLOUD_URL=http://nc.example.org\n")
    assert _suggest(tmp_path) == ""


def test_the_bundle_carries_the_address_and_ignores_it_in_git():
    makefile = (REPO / "Makefile").read_text()
    assert "scripts/nextcloud_server.sh" in makefile
    assert "config/nextcloud-server" in makefile
    assert "config/nextcloud-server" in (REPO / ".gitignore").read_text()


def test_setup_defaults_to_nextcloud_when_an_address_is_known():
    setup = (REPO / "scripts" / "setup.sh").read_text()
    assert "Choose 1 or 2 [$DEFAULT_CHOICE]" in setup
    assert "for attempt in 1 2 3" in setup


def test_setup_prefills_dkfz_but_only_a_known_address_picks_nextcloud():
    setup = (REPO / "scripts" / "setup.sh").read_text()
    assert 'STANDARD_SERVER="https://hub.dkfz.de"' in setup
    assert 'DEFAULT_SERVER="${KNOWN_SERVER:-$STANDARD_SERVER}"' in setup
    assert 'if [ -n "$KNOWN_SERVER" ]; then DEFAULT_CHOICE=1' in setup

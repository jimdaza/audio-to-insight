"""Running make setup again keeps what it does not ask about (2026-10-29:
the DKFZ API key added by hand was lost when setup rewrote .env), and every
value it writes reads back exactly."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _code(tmp_path: Path) -> Path:
    """A copy of what setup.sh needs, with the speaker model pack, so no
    Hugging Face token is asked for; no git, as in a zip copy."""
    code = tmp_path / "code"
    shutil.copytree(REPO / "scripts", code / "scripts")
    (code / "config").mkdir()
    shutil.copy(REPO / "config" / "config.example.yaml", code / "config")
    shutil.copy(REPO / "config" / "services.yaml", code / "config")
    pack = code / "model-pack" / "speaker-diarization-community-1"
    pack.mkdir(parents=True)
    (pack / "PACK.json").write_text("{}")
    return code


def _setup(
    code: Path, home: Path, answers: str, **env: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "scripts/setup.sh"],
        cwd=code,
        input=answers,
        capture_output=True,
        text=True,
        # An Apple Silicon Mac, whatever machine runs the tests.
        env={"HOME": str(home), "PATH": "/usr/bin:/bin", "A2I_MACHINE": "Darwin/arm64"}
        | env,
        timeout=60,
        check=False,
    )


def _read_env(code: Path) -> dict[str, str]:
    """The values exactly as the pipeline sees them (native.sh sources .env)."""
    out = subprocess.run(
        ["bash", "-c", "set -a; . ./.env; set +a; env"],
        cwd=code,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        check=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def test_a_second_setup_keeps_the_key_and_the_extra_settings(tmp_path):
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    first = home / "projects one"  # a space: written quoted, read back exactly
    done = _setup(code, home, f"2\n{first}\n\n")  # folder; Return skips the key
    assert done.returncode == 0, done.stdout + done.stderr
    assert _read_env(code)["PROJECTS_FOLDER"] == str(first)
    # By hand, as the owner did: the API key and a thread count.
    env = (code / ".env").read_text()
    env = env.replace("DKFZ_API_KEY=''", "DKFZ_API_KEY=key-from-itcf")
    (code / ".env").write_text(env + "NATIVE_THREADS=6\n")

    second = home / "projects-two"
    again = _setup(code, home, f"y\n2\n{second}\n")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "key from the earlier setup is kept" in again.stdout
    values = _read_env(code)
    assert values["PROJECTS_FOLDER"] == str(second)
    assert values["DKFZ_API_KEY"] == "key-from-itcf"
    assert values["NATIVE_THREADS"] == "6"
    assert (code / ".env").read_text().count("PROJECTS_FOLDER=") == 1
    assert oct((code / ".env").stat().st_mode)[-3:] == "600"


def test_saying_no_changes_nothing(tmp_path):
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    (code / ".env").write_text("DKFZ_API_KEY=keep\n")
    done = _setup(code, home, "n\n")
    assert done.returncode == 0
    assert (code / ".env").read_text() == "DKFZ_API_KEY=keep\n"


def test_a_folder_typed_with_dot_dot_is_resolved_not_refused(tmp_path):
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    done = _setup(code, home, "2\n../Interviews\n\n")  # typed in the code folder
    assert done.returncode == 0, done.stdout + done.stderr
    assert _read_env(code)["PROJECTS_FOLDER"] == str(
        (tmp_path / "Interviews").resolve()
    )
    # Inside the code folder is still refused, however it is written.
    (code / ".env").unlink()
    refused = _setup(code, home, "2\nsub/../inside\n2\n" * 3)
    assert refused.returncode == 1
    assert "Not inside the code folder" in refused.stdout


def test_a_blablador_only_computer(tmp_path):
    """Owner, 2026-10-31: the collaborator uses Blablador only. Setup asks
    which service this computer uses; choosing Blablador asks only its key
    and writes the choice, so translation and coding need no config.yaml
    edit. A second setup offers the earlier choice."""
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    folder = home / "projects"
    done = _setup(code, home, f"2\n{folder}\n2\n\n")  # Blablador; key skipped
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Helmholtz Codebase token" in done.stdout
    assert "comes from ITCF" not in done.stdout  # the DKFZ key is not asked
    values = _read_env(code)
    assert values["AUDIO_TO_INSIGHT_BACKEND"] == "blablador"
    assert values["DKFZ_API_KEY"] == ""

    again = _setup(code, home, f"y\n2\n{folder}\n")  # Return: the earlier choice
    assert again.returncode == 0, again.stdout + again.stderr
    assert _read_env(code)["AUDIO_TO_INSIGHT_BACKEND"] == "blablador"


def test_none_for_now(tmp_path):
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    done = _setup(code, home, f"2\n{home / 'p'}\n4\n")
    assert done.returncode == 0, done.stdout + done.stderr
    assert _read_env(code)["AUDIO_TO_INSIGHT_BACKEND"] == ""


def test_a_fully_local_mac(tmp_path):
    """Fully local: projects in a folder on the Mac, translation and coding
    with a model in Ollama, nothing leaves the Mac."""
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    done = _setup(code, home, f"2\n{home / 'p'}\n3\ngemma4:e4b\n")
    assert done.returncode == 0, done.stdout + done.stderr
    values = _read_env(code)
    assert values["AUDIO_TO_INSIGHT_BACKEND"] == "ollama"
    assert values["AUDIO_TO_INSIGHT_LOCAL_MODEL"] == "gemma4:e4b"
    refused = _setup(code, home, f"y\n2\n{home / 'p'}\n3\nqwen3:cloud\n")
    assert "cloud models" in refused.stdout + refused.stderr
    assert _read_env(code)["AUDIO_TO_INSIGHT_LOCAL_MODEL"] == "gemma4:e4b"  # kept


def test_the_vm_offers_no_ollama(tmp_path):
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    done = subprocess.run(
        ["bash", "scripts/setup.sh"],
        cwd=code,
        input=f"2\n{home / 'p'}\n3\n1\n\n",
        capture_output=True,
        text=True,
        env={"HOME": str(home), "PATH": "/usr/bin:/bin", "A2I_CONTAINER": "1"},
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "The VM has no Ollama" in done.stdout + done.stderr
    assert _read_env(code)["AUDIO_TO_INSIGHT_BACKEND"] == "dkfz"


def test_a_mac_without_apple_silicon_gets_no_local_model(tmp_path):
    """The local model runs in Ollama on the Apple GPU (Metal): every Mac
    from M1 on (owner, 2026-10-31); an Intel Mac is not offered it."""
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    done = _setup(code, home, f"2\n{home / 'p'}\n3\n4\n", A2I_MACHINE="Darwin/x86_64")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Apple Silicon (M1 or later)" in done.stdout + done.stderr
    assert _read_env(code)["AUDIO_TO_INSIGHT_BACKEND"] == ""


def test_another_service_in_the_file_is_offered_and_its_key_kept(tmp_path):
    """A third OpenAI-compatible service is an entry in services.yaml: setup
    lists it, asks its key, writes its variable once."""
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    services = code / "config" / "services.yaml"
    services.write_text(
        services.read_text().replace(
            "\n  # --- A model in Ollama on this Mac.",
            "\n  institute:\n    type: openai\n    label: Institute API\n"
            "    url: https://llm.example.org/v1\n    key: INSTITUTE_API_KEY\n"
            "    key_from: a key from the institute\n    where: inside the institute\n"
            "    cleared: owner, 2026-10-31 (test)\n"
            "\n  # --- A model in Ollama on this Mac.",
        )
    )
    done = _setup(code, home, f"2\n{home / 'p'}\n3\n\n")  # 3 = the new service
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Institute API (inside the institute)" in done.stdout
    assert "a key from the institute" in done.stdout
    values = _read_env(code)
    assert values["AUDIO_TO_INSIGHT_BACKEND"] == "institute"
    assert values["INSTITUTE_API_KEY"] == ""
    env = (
        (code / ".env")
        .read_text()
        .replace("INSTITUTE_API_KEY=''", "INSTITUTE_API_KEY=abc")
    )
    (code / ".env").write_text(env)
    again = _setup(code, home, f"y\n2\n{home / 'p'}\n")
    assert again.returncode == 0, again.stdout + again.stderr
    assert (code / ".env").read_text().count("INSTITUTE_API_KEY=") == 1
    assert _read_env(code)["INSTITUTE_API_KEY"] == "abc"


def _service(code: Path, home: Path, answers: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "scripts/service.sh"],
        cwd=code,
        input=answers,
        capture_output=True,
        text=True,
        env={"HOME": str(home), "PATH": "/usr/bin:/bin", "A2I_MACHINE": "Darwin/arm64"},
        timeout=60,
        check=False,
    )


def test_make_service_changes_the_service_and_nothing_else(tmp_path):
    """Owner, 2026-11-01: switching the service must not mean the whole
    setup again (the Nextcloud login): make service asks only that."""
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    folder = home / "projects"
    assert _setup(code, home, f"2\n{folder}\n4\n").returncode == 0  # none yet
    env = (code / ".env").read_text()
    (code / ".env").write_text(
        env.replace("DKFZ_API_KEY=''", "DKFZ_API_KEY=itcf") + "NATIVE_THREADS=6\n"
    )
    before = _read_env(code)

    done = _service(code, home, "2\n\n")  # Blablador; key skipped
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Helmholtz Codebase token" in done.stdout
    after = _read_env(code)
    assert after["AUDIO_TO_INSIGHT_BACKEND"] == "blablador"
    for kept in ("PROJECTS_FOLDER", "RCLONE_CONF", "HF_TOKEN", "NATIVE_THREADS"):
        assert after[kept] == before[kept]
    assert after["DKFZ_API_KEY"] == "itcf"  # the other service's key, kept
    text = (code / ".env").read_text()
    assert text.count("AUDIO_TO_INSIGHT_BACKEND=") == 1
    assert text.count("# The service this computer translates") == 1
    assert oct((code / ".env").stat().st_mode)[-3:] == "600"

    again = _service(code, home, "3\ngemma4:e4b\n")  # a model on this Mac
    assert again.returncode == 0, again.stdout + again.stderr
    after = _read_env(code)
    assert (
        after["AUDIO_TO_INSIGHT_BACKEND"],
        after["AUDIO_TO_INSIGHT_LOCAL_MODEL"],
    ) == (
        "ollama",
        "gemma4:e4b",
    )
    assert after["PROJECTS_FOLDER"] == before["PROJECTS_FOLDER"]


def test_make_service_needs_a_setup_first(tmp_path):
    code, home = _code(tmp_path), tmp_path / "home"
    home.mkdir()
    done = _service(code, home, "1\n")
    assert done.returncode == 1 and "make setup first" in done.stdout
    assert not (code / ".env").exists()

"""The Linux VM's files (docs/VM.md, docs/design/LINUX-VM.md): the image is
pinned in every input, the container is locked down, runs come from a
systemd timer and never overlap, and setup writes into the settings folder.

What only a real VM shows (Docker, systemd, the speech test on its CPU) is
checked there: sudo scripts/vm.sh install and doctor."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DOCKERFILE = (REPO / "vm" / "Dockerfile").read_text()
VM_SH = (REPO / "scripts" / "vm.sh").read_text()
LOCKS = ("pipeline", "lid", "omnilingual", "build")


def _versions(path: Path) -> dict[str, str]:
    found = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", line)
        if m:
            found[m.group(1).lower().replace("_", "-")] = m.group(2)
    return found


class TestTheImageIsPinned:
    def test_the_base_image_by_digest(self):
        base = re.search(r"^ARG BASE=(\S+)$", DOCKERFILE, re.MULTILINE).group(1)
        assert re.fullmatch(r"debian:trixie-slim@sha256:[0-9a-f]{64}", base)
        assert ":latest" not in DOCKERFILE

    def test_debian_packages_from_a_snapshot(self):
        assert re.search(
            r"^ARG DEBIAN_SNAPSHOT=\d{8}T\d{6}Z$", DOCKERFILE, re.MULTILINE
        )
        assert "snapshot.debian.org" in DOCKERFILE

    def test_downloads_are_checked_against_their_hash(self):
        for arg in ("UV_SHA256", "SHA256_RCLONE"):
            assert re.search(rf"^ARG {arg}=[0-9a-f]{{64}}$", DOCKERFILE, re.MULTILINE)
            assert f'echo "${{{arg}}}' in DOCKERFILE
        for arg in ("PUNKT_SHA256",):
            assert re.search(rf"^ARG {arg}=[0-9a-f]{{64}}$", DOCKERFILE, re.MULTILINE)
        assert re.search(r"^ARG PUNKT_COMMIT=[0-9a-f]{40}$", DOCKERFILE, re.MULTILINE)
        assert DOCKERFILE.count("sha256sum -c -") == 3

    def test_the_same_rclone_as_the_mac(self):
        mac = re.search(
            r"^RCLONE_PIN=(\S+)$",
            (REPO / "scripts/native.sh").read_text(),
            re.MULTILINE,
        )
        assert f"ARG PIN_RCLONE={mac.group(1)}\n" in DOCKERFILE
        # rclone reads every RCLONE_* variable as a flag (a build ARG is one).
        assert not re.search(r"^ARG RCLONE_", DOCKERFILE, re.MULTILINE)

    def test_python_by_patch_release(self):
        assert re.search(r"^ARG PYTHON_PIPELINE=3\.11\.\d+$", DOCKERFILE, re.MULTILINE)
        assert re.search(r"^ARG PYTHON_SIDE=3\.12\.\d+$", DOCKERFILE, re.MULTILINE)

    def test_every_environment_from_its_lock_with_hashes(self):
        assert "--require-hashes" in DOCKERFILE and "--no-deps" in DOCKERFILE
        assert (
            "--build-constraints /tmp/requirements/build.linux.lock.txt" in DOCKERFILE
        )
        for env, lock in (
            ("venv", "pipeline"),
            ("venv-lid", "lid"),
            ("venv-omnilingual", "omnilingual"),
        ):
            assert f"make_env {env} " in DOCKERFILE and f" {lock};" in DOCKERFILE

    @pytest.mark.parametrize("name", LOCKS)
    def test_every_locked_file_has_its_hash(self, name):
        text = (REPO / "requirements" / f"{name}.linux.lock.txt").read_text()
        entries = re.findall(
            r"^(\S+(?:==| @ )\S+) \\\n((?:\s+--hash=sha256:[0-9a-f]{64}.*\n)+)",
            text,
            re.MULTILINE,
        )
        requirements = re.findall(r"^[A-Za-z0-9]\S*(?:==| @ )", text, re.MULTILINE)
        assert entries and len(entries) == len(requirements)

    @pytest.mark.parametrize("name", ("pipeline", "lid", "omnilingual"))
    def test_the_macs_versions(self, name):
        """The VM runs what the Mac runs; only the builds differ (+cpu)."""
        mac = _versions(REPO / "requirements" / f"{name}.lock.txt")
        linux = _versions(REPO / "requirements" / f"{name}.linux.lock.txt")
        for package, version in linux.items():
            if package in mac:
                assert version.split("+")[0] == mac[package], package
        assert linux["torch"] == "2.8.0+cpu"

    def test_fairseq2ns_cpu_build_by_its_exact_file(self):
        text = (REPO / "requirements" / "omnilingual.linux.lock.txt").read_text()
        assert re.search(
            r"^fairseq2n @ https://fair\.pkg\.atmeta\.com/\S+0\.6%2Bcpu-cp312\S+\.whl \\\n"
            r"\s+--hash=sha256:[0-9a-f]{64}",
            text,
            re.MULTILINE,
        )
        assert "--extra-index-url" not in text  # nothing else from that index


class TestTheContainer:
    def test_never_root_and_a_clean_stop(self):
        assert "\nUSER 10001:10001\n" in DOCKERFILE
        assert 'ENTRYPOINT ["/usr/bin/tini", "--",' in DOCKERFILE

    def test_only_committed_code_goes_in(self):
        assert 'git -C "$REPO" archive --format=tar HEAD' in VM_SH
        assert 'git -C "$REPO" diff --quiet HEAD' in VM_SH

    def test_locked_down(self):
        for flag in (
            "--read-only",
            "--cap-drop ALL",
            "--security-opt no-new-privileges",
            '--memory "$MEMORY" --memory-swap "$(( ${MEMORY%g} + ${SWAP%g} ))g"',
            '--user "$UID_GID"',
            '"$SETTINGS:$INSIDE/settings:$settings_mode"',
        ):
            assert flag in VM_SH, flag

    def test_the_build_uses_the_default_network(self):
        """BuildKit refuses --network bridge by name ("network mode
        \"bridge\" not supported by buildkit", Debian 13, buildx 0.13.1,
        found 2026-12-10): the image build maps bridge to BuildKit's
        default network and keeps host, none and a custom network; only
        docker run carries NETWORK as set."""
        assert '--network "${NETWORK/bridge/default}"' in VM_SH
        # The run is unchanged: bridge is valid for docker run.
        assert '--network "$NETWORK" --stop-timeout 120' in VM_SH
        assert '--network "$NETWORK" -f' not in VM_SH

    def test_swap_for_whispers_loading(self):
        """Whisper float32 peaks at about 12.5 GB while loading (measured in
        the image): the install offers swap, the container may use it."""
        assert "SWAP=8g" in VM_SH and "ensure_swap" in VM_SH
        assert 'grep -qs "^$SWAP_FILE " /etc/fstab' in VM_SH

    def test_one_run_at_a_time(self):
        assert '--name "$NAME"' in VM_SH and "A run is going" in VM_SH
        # The VM's own name, not the container's (random, new with every
        # run): one machine in the lock notes and Processing/_machines/.
        assert '-e "HOSTNAME_OVERRIDE=$(hostname)"' in VM_SH

    def test_the_build_certificate_is_never_kept(self):
        helper = (REPO / "vm" / "with-ca.sh").read_text()
        assert "/run/secrets/ca" in helper and "trap 'rm -f" in helper
        assert "COPY vm/with-ca.sh" in DOCKERFILE
        final = DOCKERFILE.rsplit("\nFROM ", 1)[1]
        assert (
            "with-ca" not in final
            and "COPY --from=build /opt/audio-to-insight" in final
        )

    def test_the_container_script_refuses_to_run_outside(self, tmp_path):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
        done = subprocess.run(
            ["bash", str(REPO / "scripts" / "container.sh"), "run"],
            capture_output=True, text=True, env=env, check=False,
        )  # fmt: skip
        assert done.returncode == 1 and "inside the VM's container" in done.stdout

    def test_the_same_environment_as_the_mac(self):
        """Both source the one list of model folders and code version."""
        for script in ("native.sh", "container.sh"):
            text = (REPO / "scripts" / script).read_text()
            assert '. "$REPO/scripts/runtime_env.sh"' in text
            assert (
                'a2i_runtime_env "$MODELS" "$CACHE"' in text
                and "a2i_code_version" in text
            )
            assert '. "$REPO/scripts/privacy_env.sh"' in text


class TestTheSchedule:
    def test_one_run_then_exit(self):
        unit = (REPO / "vm" / "audio-to-insight.service").read_text()
        assert "Type=oneshot" in unit and "Restart=" not in unit
        assert "ExecStart=@APP@/scripts/vm.sh run" in unit
        assert "ExecStopPost=-/usr/bin/docker stop" in unit

    def test_counted_from_the_end_of_the_last_run(self):
        timer = (REPO / "vm" / "audio-to-insight.timer").read_text()
        assert "OnUnitInactiveSec=@EVERY@min" in timer
        assert "WantedBy=timers.target" in timer

    @pytest.mark.skipif(os.geteuid() != 0, reason="vm.sh asks for root")
    def test_schedule_writes_the_units(self, tmp_path):
        units = tmp_path / "units"
        units.mkdir()
        fake = tmp_path / "bin"
        fake.mkdir()
        (fake / "systemctl").write_text('#!/bin/sh\necho "$@" >> "$LOG"\n')
        (fake / "systemctl").chmod(0o755)
        env = {
            "PATH": f"{fake}:/usr/bin:/bin",
            "A2I_UNIT_DIR": str(units),
            "A2I_VM_TOP": str(tmp_path / "top"),
            "LOG": str(tmp_path / "log"),
        }
        done = subprocess.run(
            ["bash", str(REPO / "scripts" / "vm.sh"), "schedule", "90"],
            capture_output=True, text=True, env=env, check=False,
        )  # fmt: skip
        assert done.returncode == 0, done.stdout + done.stderr
        service = (units / "audio-to-insight.service").read_text()
        assert f"ExecStart={REPO}/scripts/vm.sh run" in service and "@" not in service
        assert (
            "OnUnitInactiveSec=90min" in (units / "audio-to-insight.timer").read_text()
        )
        assert "enable --now audio-to-insight.timer" in (tmp_path / "log").read_text()
        too_often = subprocess.run(
            ["bash", str(REPO / "scripts" / "vm.sh"), "schedule", "5"],
            capture_output=True, text=True, env=env, check=False,
        )  # fmt: skip
        assert too_often.returncode == 1


def test_setup_on_the_vm_writes_the_settings_folder(tmp_path):
    """Nextcloud only, every file in settings/, rclone.conf by its absolute
    path (the program folder is the read-only image)."""
    code = tmp_path / "code"
    shutil.copytree(REPO / "scripts", code / "scripts")
    (code / "config").mkdir()
    shutil.copy(REPO / "config" / "config.example.yaml", code / "config")
    shutil.copy(REPO / "config" / "services.yaml", code / "config")
    pack = code / "model-pack" / "speaker-diarization-community-1"
    pack.mkdir(parents=True)
    (pack / "PACK.json").write_text("{}")
    # The browser login and the WebDAV check, stood in for.
    (code / "scripts" / "nextcloud_login.sh").write_text(
        "#!/bin/sh\nprintf 'NC_USER=a2i\\nNC_PASS=secret\\n"
        "NC_URL=https://cloud.example.org/remote.php/dav/files/ID1/\\n'\n"
    )
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "curl").write_text("#!/bin/sh\ncat >/dev/null\nprintf 207\n")
    (fake / "curl").chmod(0o755)
    settings = tmp_path / "settings"
    done = subprocess.run(
        ["bash", "scripts/setup.sh"],
        cwd=code,
        input="https://cloud.example.org\n\n",
        capture_output=True,
        text=True,
        env={
            "HOME": str(tmp_path),
            "PATH": f"{fake}:/usr/bin:/bin",
            "A2I_SETTINGS": str(settings),
            "A2I_NEXTCLOUD_ONLY": "1",
        },
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (
        "Choose 1 or 2" not in done.stdout and "A folder on this Mac" not in done.stdout
    )
    env = (settings / ".env").read_text()
    assert "NEXTCLOUD_USER=a2i" in env
    assert f"RCLONE_CONF={settings}/config/rclone.conf" in env
    assert "type = webdav" in (settings / "config" / "rclone.conf").read_text()
    assert (settings / "config" / "config.yaml").exists()
    assert not (code / ".env").exists()


def test_the_commands_both_machines_share_are_written_once():
    """Merge 7 of the 2026-10-30 audit: bench, wer, warmup, new-project and
    forget-project are one function (runtime_env.sh), not two copies."""
    shared = (REPO / "scripts" / "runtime_env.sh").read_text()
    assert "a2i_python_command()" in shared
    for script in ("native.sh", "container.sh"):
        text = (REPO / "scripts" / script).read_text()
        assert "a2i_python_command " in text
        assert "--new-project" not in text and "bench.summarize" not in text

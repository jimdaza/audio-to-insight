"""Tests for multi-project configuration and per-project state.

The regression that matters: two projects can both have ID1/REC001.m4a. If
local state were keyed only by participant and file name, the second project's
recording would find the first one's completion sentinel and be skipped as
already done, with no error anywhere.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from audio_to_insight import layout, nextcloud, pipeline, state
from audio_to_insight.config import Config, ConfigError, Project, _load_nextcloud

CFG = Path("config.yaml")


def _projects(nc_raw):
    return _load_nextcloud(nc_raw, CFG).projects


class TestProjectConfig:
    def test_list_of_names(self):
        projects = _projects({"remote": "nc", "projects": ["Alpha", "Beta Study"]})
        assert [p.name for p in projects] == ["Alpha", "Beta Study"]
        assert all(p.folders == layout.FOLDERS for p in projects)

    def test_paths_follow_the_layout(self):
        (project,) = _projects({"remote": "nc", "projects": ["Beta Study"]})
        assert project.path("recordings") == "nc:Beta Study/Recordings"
        assert (
            project.path("working_on", "ID1", "REC001")
            == "nc:Beta Study/Transcriptions/Working_On/ID1/REC001"
        )

    def test_a_name_mapping_still_loads(self):
        (project,) = _projects({"remote": "nc", "projects": [{"name": "Old"}]})
        assert project.folders == layout.FOLDERS

    def test_folder_mappings_and_project_root_are_refused(self):
        for raw in (
            {"remote": "nc", "projects": [{"name": "X", "folders": {"inbox": "In"}}]},
            {"remote": "nc", "project_root": "Example Study"},
        ):
            with pytest.raises(ConfigError, match="no longer read"):
                _projects(raw)

    def test_no_projects_with_discovery_off_is_an_error(self):
        with pytest.raises(ConfigError, match="empty"):
            _projects({"remote": "nc", "projects": [], "discover": False})

    def test_no_projects_is_fine_with_discovery(self):
        assert _projects({"remote": "nc"}) == []

    def test_duplicate_project_is_an_error(self):
        with pytest.raises(ConfigError, match="twice"):
            _projects({"remote": "nc", "projects": ["A B", "A_B"]})

    def test_example_config_loads(self, tmp_path, monkeypatch):
        repo = Path(__file__).resolve().parent.parent
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(tmp_path))
        (tmp_path / "state").mkdir()
        config = Config.load(repo / "config" / "config.example.yaml")
        # New projects are found by marker; the example lists none, so no
        # project (an older one included) is processed just because it is named here.
        assert config.nextcloud.discover is True
        assert config.nextcloud.projects == []
        assert config.transcription.compute_type == "float32"


def _config(tmp_path):
    config = Config.__new__(Config)
    config.data_dir = tmp_path
    return config


def _remote(project, participant="ID1", name="REC001.m4a"):
    return nextcloud.RemoteFile(
        path=project.path("recordings", participant, name),
        name=name,
        size=1,
        participant_id=participant,
    )


class TestPerProjectState:
    def test_same_file_in_two_projects_does_not_collide(self, tmp_path):
        config = _config(tmp_path)
        alpha = Project(remote="nc", name="Alpha")
        beta = Project(remote="nc", name="Beta Study")

        alpha_out = pipeline.local_output_dir(config, alpha, _remote(alpha))
        beta_out = pipeline.local_output_dir(config, beta, _remote(beta))
        assert alpha_out != beta_out

        state.mark_complete(
            alpha_out,
            source_file="ID1/REC001.m4a",
            outputs=[],
            model="large-v3",
            compute_type="int8",
            language="de",
            duration_seconds=1.0,
            wall_seconds=1.0,
            uploaded=True,
        )
        assert state.is_complete(alpha_out)
        assert not state.is_complete(beta_out)


class TestLayoutGate:
    def test_missing_project_folder_is_skipped(self, monkeypatch):
        def missing(root, depth=2):
            raise nextcloud.NextcloudError("directory not found")

        monkeypatch.setattr(nextcloud, "list_dirs", missing)
        assert not pipeline.check_layout(Project(remote="nc", name="Typo"))

    def test_dry_run_without_recordings_creates_nothing(self, monkeypatch, caplog):
        made = []
        monkeypatch.setattr(nextcloud, "list_dirs", lambda root, depth=2: set())
        monkeypatch.setattr(nextcloud, "make_dir", made.append)
        project = Project(remote="nc", name="Empty")
        assert not pipeline.check_layout(project, dry_run=True)
        assert made == []
        assert "a real run will create it" in caplog.text

    def test_complete_project_passes(self, monkeypatch):
        monkeypatch.setattr(
            nextcloud, "list_dirs", lambda root, depth=2: set(layout.all_dirs())
        )
        monkeypatch.setattr(nextcloud, "dir_readable", lambda path: True)
        assert pipeline.check_layout(Project(remote="nc", name="Good"))


class TestRclonePassword:
    def test_env_var_name_follows_rclone_convention(self):
        assert nextcloud.password_env_var("nc") == "RCLONE_CONFIG_NC_PASS"
        assert nextcloud.password_env_var("my-cloud") == "RCLONE_CONFIG_MY_CLOUD_PASS"

    def test_password_is_obscured_via_stdin_not_argv(self, monkeypatch):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs.get("input")))

            class R:
                returncode = 0
                stdout = "OBSCURED\n"
                stderr = ""

            return R()

        monkeypatch.setattr(nextcloud.subprocess, "run", fake_run)
        monkeypatch.setenv("NEXTCLOUD_APP_PASSWORD", "s3cret")
        monkeypatch.delenv("RCLONE_CONFIG_NC_PASS", raising=False)
        nextcloud.use_password_from_env("nc")

        ((cmd, stdin),) = calls
        assert "s3cret" not in cmd
        assert stdin == "s3cret"
        assert nextcloud.os.environ["RCLONE_CONFIG_NC_PASS"] == "OBSCURED"

    def test_no_password_means_no_override(self, monkeypatch):
        monkeypatch.delenv("NEXTCLOUD_APP_PASSWORD", raising=False)
        monkeypatch.delenv("RCLONE_CONFIG_NC_PASS", raising=False)
        nextcloud.use_password_from_env("nc")
        assert "RCLONE_CONFIG_NC_PASS" not in nextcloud.os.environ


class TestMissingFolders:
    """Owner's decision: a project needs only its marker and Recordings/. A
    real run creates every other missing folder, with its README; a dry run
    only says it would. Recordings/ is never created or written."""

    def _setup(self, monkeypatch, dirs, readable):
        made, notes = [], {}
        state = {"readable": readable}
        monkeypatch.setattr(nextcloud, "list_dirs", lambda root, depth=2: dirs)

        def make_dir(path):
            made.append(path)
            state["readable"] = state.get("after_mkdir", True)

        monkeypatch.setattr(nextcloud, "make_dir", make_dir)
        monkeypatch.setattr(nextcloud, "dir_readable", lambda path: state["readable"])
        monkeypatch.setattr(
            nextcloud, "write_text", lambda path, text: notes.__setitem__(path, text)
        )
        return made, state, notes

    def test_dry_run_continues_and_creates_nothing(self, monkeypatch):
        made, _, notes = self._setup(monkeypatch, {"Recordings"}, False)
        assert pipeline.check_layout(Project(remote="nc", name="P"), dry_run=True)
        assert made == [] and notes == {}

    def test_only_recordings_creates_the_whole_layout(self, monkeypatch):
        made, _, notes = self._setup(
            monkeypatch, {"Recordings", "Recordings/ID1"}, False
        )
        assert pipeline.check_layout(Project(remote="nc", name="P"))
        assert made == [
            "nc:P/Analysis",
            "nc:P/Analysis/AI_Coding",  # the AI coding pass (2026-10-31)
            "nc:P/Processing",
            "nc:P/Transcriptions",
            "nc:P/Transcriptions/AI_Backup",
            "nc:P/Transcriptions/Translated",
            "nc:P/Transcriptions/Working_On",
        ]
        assert (
            notes["nc:P/Transcriptions/Working_On/README.txt"]
            == (layout.READMES["Transcriptions/Working_On"])
        )
        assert not any("Recordings" in p for p in made + list(notes))

    def test_real_run_creates_missing_processing(self, monkeypatch):
        made, _, _ = self._setup(
            monkeypatch, set(layout.all_dirs()) - {"Processing"}, False
        )
        assert pipeline.check_layout(Project(remote="nc", name="P"))
        assert made == ["nc:P/Processing"]

    def test_listed_but_unopenable_counts_as_missing(self, monkeypatch):
        """Pilot: Nextcloud still listed a deleted Processing/ it could not open."""
        made, _, _ = self._setup(monkeypatch, set(layout.all_dirs()), False)
        assert pipeline.check_layout(Project(remote="nc", name="P"))
        assert made == ["nc:P/Processing"]

    def test_still_unopenable_after_creating_skips_project(self, monkeypatch, caplog):
        _made, state, _ = self._setup(monkeypatch, set(layout.all_dirs()), False)
        state["after_mkdir"] = False
        assert not pipeline.check_layout(Project(remote="nc", name="P"))
        assert "web interface" in caplog.text

    def test_translated_failing_is_only_a_warning(self, monkeypatch, caplog):
        _made, _, _ = self._setup(
            monkeypatch, set(layout.all_dirs()) - {"Transcriptions/Translated"}, True
        )

        def make_dir(path):
            raise nextcloud.NextcloudError("403")

        monkeypatch.setattr(nextcloud, "make_dir", make_dir)
        assert pipeline.check_layout(Project(remote="nc", name="P"))
        assert "reviewers need it" in caplog.text

    def test_marker_in_an_empty_folder_sets_up_the_project(self, monkeypatch, caplog):
        """Owner's request: a marker dropped into an empty folder creates the
        whole layout, Recordings/ included (empty), and the project README."""
        made, _, notes = self._setup(monkeypatch, set(), False)
        monkeypatch.setattr(nextcloud, "list_files", lambda p: {})
        assert not pipeline.check_layout(Project(remote="nc", name="P"))
        assert made[0] == "nc:P/Recordings"
        assert "nc:P/Transcriptions/Working_On" in made
        assert notes["nc:P/README.txt"] == layout.root_readme()
        assert not any(p.startswith("nc:P/Recordings/") for p in notes)
        assert "Put the interview audio in Recordings" in caplog.text

    def test_existing_project_readme_is_kept(self, monkeypatch):
        _made, _, notes = self._setup(monkeypatch, set(), False)
        monkeypatch.setattr(
            nextcloud, "list_files", lambda p: {"README.txt": {"IsDir": False}}
        )
        pipeline.check_layout(Project(remote="nc", name="P"))
        assert "nc:P/README.txt" not in notes

    def test_never_inside_recordings(self, monkeypatch):
        monkeypatch.setattr(nextcloud, "_READ_ONLY", {"nc:P/Recordings"})
        import pytest

        with pytest.raises(nextcloud.ReadOnlyViolation):
            nextcloud.make_dir("nc:P/Recordings/new")


class TestComputeType:
    def _load(self, tmp_path, monkeypatch, compute_type):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(tmp_path))
        (tmp_path / "state").mkdir(exist_ok=True)
        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            "nextcloud: {remote: nc, projects: [P]}\n"
            + (
                f"transcription: {{compute_type: {compute_type}}}\n"
                if compute_type
                else ""
            ),
            encoding="utf-8",
        )
        return Config.load(cfg)

    def test_default_is_float32(self, tmp_path, monkeypatch):
        assert (
            self._load(tmp_path, monkeypatch, None).transcription.compute_type
            == "float32"
        )

    def test_int8_is_refused(self, tmp_path, monkeypatch):
        with pytest.raises(ConfigError, match="float32 everywhere"):
            self._load(tmp_path, monkeypatch, "int8")


class TestRuntimePaths:
    """Everything lives under the home folder (AUDIO_TO_INSIGHT_HOME)."""

    def _load(self, tmp_path, monkeypatch, output):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        monkeypatch.setenv("AUDIO_TO_INSIGHT_HOME", str(tmp_path))
        (tmp_path / "state").mkdir(exist_ok=True)
        cfg = tmp_path / "c.yaml"
        bench = f"benchmark: {{output: {output}}}\n" if output else ""
        cfg.write_text("nextcloud: {remote: nc}\n" + bench, encoding="utf-8")
        return Config.load(cfg)

    def test_old_container_path_maps_to_the_state_dir(self, tmp_path, monkeypatch):
        # config.yaml files copied from an older example still say this.
        config = self._load(tmp_path, monkeypatch, "/state/bench.jsonl")
        assert config.bench_path == tmp_path / "state" / "bench.jsonl"

    def test_data_and_state_dirs_are_in_the_home_folder(self, tmp_path, monkeypatch):
        config = self._load(tmp_path, monkeypatch, None)
        assert config.data_dir == tmp_path
        assert config.state_dir == tmp_path / "state"

    def test_home_folder_default(self, monkeypatch):
        from audio_to_insight import config as config_module

        monkeypatch.delenv("AUDIO_TO_INSIGHT_HOME", raising=False)
        monkeypatch.delenv("AUDIO_TO_INSIGHT_TOP", raising=False)
        top = Path.home() / "audio-to-insight"
        assert config_module.top_dir() == top
        assert config_module.home_dir() == top / "system"

    def test_relative_path_is_under_state_dir(self, tmp_path, monkeypatch):
        config = self._load(tmp_path, monkeypatch, "rows.jsonl")
        assert config.bench_path == tmp_path / "state" / "rows.jsonl"

    def test_default(self, tmp_path, monkeypatch):
        assert self._load(tmp_path, monkeypatch, None).bench_path == (
            tmp_path / "state" / "bench.jsonl"
        )

    def test_other_absolute_path_is_kept(self, tmp_path, monkeypatch):
        target = tmp_path / "elsewhere.jsonl"
        assert self._load(tmp_path, monkeypatch, str(target)).bench_path == target

    def test_rclone_config_path_can_be_set(self, monkeypatch):
        import importlib

        from audio_to_insight import nextcloud

        monkeypatch.setenv("AUDIO_TO_INSIGHT_RCLONE_CONF", "/x/rclone.conf")
        try:
            assert importlib.reload(nextcloud).COMMON_FLAGS == [
                "--config",
                "/x/rclone.conf",
            ]
        finally:
            monkeypatch.delenv("AUDIO_TO_INSIGHT_RCLONE_CONF")
            importlib.reload(nextcloud)

    def test_rclone_config_defaults_to_the_repository(self, monkeypatch):
        import importlib

        from audio_to_insight import nextcloud

        monkeypatch.delenv("AUDIO_TO_INSIGHT_RCLONE_CONF", raising=False)
        repo = Path(__file__).resolve().parent.parent
        assert importlib.reload(nextcloud).COMMON_FLAGS == [
            "--config",
            str(repo / "config" / "rclone.conf"),
        ]

    def test_benchmark_rows_record_the_runtime(self, tmp_path, monkeypatch):
        from audio_to_insight import bench

        monkeypatch.setenv("AUDIO_TO_INSIGHT_RUNTIME", "native-macos")
        assert bench._host_facts()["runtime"] == "native-macos"

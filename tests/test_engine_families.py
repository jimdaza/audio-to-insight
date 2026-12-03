"""Engine families: one forced engine per run, suffixed output, one transcript
per reviewer (owner's decisions, 2026-10-09).

  - make run (auto): Georgian -> Omnilingual, everything else -> Whisper.
  - make run ENGINE=omni / ENGINE=whisper: one engine for the whole run.
  - AI_Backup files and the completion marker carry the engine family:
    REC001_transcript.w.docx, REC001.om.txt, .complete.om.json. So a recording
    can be transcribed once per family and neither overwrites the other.
  - An auto run skips a recording with any marker; a forced run only one with
    its own family's marker. The plain .complete.json of earlier runs counts
    as Whisper's.
  - Reviewers get one transcript per recording, in Working_On under the plain
    name: another engine's output goes to AI_Backup only.
"""

from __future__ import annotations

import json
from typing import ClassVar

import pytest
from test_no_overwrite import (  # noqa: F401 - the pipeline fixture
    AUDIO,
    BACKUP,
    DOCX,
    WORKING,
    entry,
    run,
    working_on_writes,
    world,
)

from audio_to_insight import (
    config,
    engines,
    nextcloud,
    pipeline,
    state,
    transcribe,
    wer,
)
from audio_to_insight.config import Config, ConfigError

W, OM, LEGACY = state.marker_name("w"), state.marker_name("om"), state.SENTINEL_NAME


# -- names ---------------------------------------------------------------------


class TestNames:
    def test_markers(self):
        assert (W, OM) == (".complete.w.json", ".complete.om.json")
        assert state.family_of_marker(W) == "w"
        assert state.family_of_marker(OM) == "om"
        assert state.family_of_marker(LEGACY) == "w"  # before families: Whisper
        assert state.family_of_marker("REC001.json") is None

    @pytest.mark.parametrize(
        "name, family, expected",
        [
            ("REC001.json", "w", "REC001.w.json"),
            ("REC001_transcript.docx", "om", "REC001_transcript.om.docx"),
            (".stages.json", "om", ".stages.om.json"),
            ("ID1 2026.10.01.txt", "w", "ID1 2026.10.01.w.txt"),
        ],
    )
    def test_suffixed(self, name, family, expected):
        assert state.suffixed(name, family) == expected

    def test_machine_docx_names(self):
        assert state.machine_docx_names(DOCX, "w") == {DOCX, "REC001_transcript.w.docx"}
        assert state.machine_docx_names(DOCX, "om") == {"REC001_transcript.om.docx"}

    def test_engine_families(self):
        assert engines.family("whispermlx") == engines.family("whisperx") == "w"
        assert engines.family("omnilingual") == "om"


# -- when is a recording done? ----------------------------------------------------


class TestDecide:
    @pytest.mark.parametrize("marker", [W, OM, LEGACY])
    def test_auto_run_skips_any_finished_recording(self, marker):
        assert state.decide({"x", marker}) == state.DONE

    def test_forced_run_needs_its_own_marker(self):
        assert state.decide({W}, "om") == state.PROCESS
        assert state.decide({OM}, "w") == state.PROCESS
        assert state.decide({OM}, "om") == state.DONE
        assert state.decide({W, OM}, "w") == state.DONE

    def test_old_plain_marker_counts_as_whisper(self):
        assert state.decide({LEGACY}, "w") == state.DONE
        assert state.decide({LEGACY}, "om") == state.PROCESS

    def test_nothing_there(self):
        assert state.decide(None, "om") == state.PROCESS
        assert state.decide(set(), None) == state.PROCESS


# -- Working_On: one transcript per recording ------------------------------------


class TestOneTranscriptForReviewers:
    WO: ClassVar = {DOCX: entry(), AUDIO: entry(size=9, sha1="cc")}

    def plan(self, backup, family):
        return state.working_on_plan(
            self.WO, backup, DOCX, AUDIO, state.machine_docx_names(DOCX, family)
        )[0]

    def test_another_engines_output_never_replaces_it(self):
        # Working_On holds Whisper's untouched DOCX; Omnilingual now runs.
        backup = {"REC001_transcript.w.docx": entry()}
        assert self.plan(backup, "om") == state.WO_LEAVE

    def test_same_engine_may_replace_its_untouched_copy(self):
        assert self.plan({"REC001_transcript.w.docx": entry()}, "w") == state.WO_REPLACE
        assert (
            self.plan({"REC001_transcript.om.docx": entry()}, "om") == state.WO_REPLACE
        )

    def test_old_plain_copy_counts_as_whisper(self):
        assert self.plan({DOCX: entry()}, "w") == state.WO_REPLACE
        assert self.plan({DOCX: entry()}, "om") == state.WO_LEAVE

    def test_an_edited_copy_is_never_replaced(self):
        wo = {DOCX: entry(size=7, sha1="edited"), AUDIO: entry()}
        backup = {"REC001_transcript.w.docx": entry()}
        plan, _ = state.working_on_plan(
            wo, backup, DOCX, AUDIO, state.machine_docx_names(DOCX, "w")
        )
        assert plan == state.WO_LEAVE


# -- forcing an engine ------------------------------------------------------------


class TestForce:
    @pytest.mark.parametrize(
        "given, expected",
        [
            (None, "auto"),
            ("", "auto"),
            ("auto", "auto"),
            ("Omni", "omni"),
            ("om", "omni"),
            ("omnilingual", "omni"),
            ("whisper", "whisper"),
            ("W", "whisper"),
        ],
    )
    def test_spellings(self, given, expected):
        assert engines.check_force(given) == expected

    def test_unknown_is_refused(self):
        with pytest.raises(engines.RouteError):
            engines.check_force("whisperx")

    def test_plan(self):
        routes = {"ka": "omnilingual"}
        assert engines.plan("de", routes, "whispermlx", "omni") == "omnilingual"
        assert engines.plan("ka", routes, "whispermlx", "whisper") == "whispermlx"
        assert engines.plan(None, routes, "whispermlx", "omni") == "omnilingual"
        assert engines.plan("ka", routes, "whispermlx", "auto") == "omnilingual"

    def _load(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        (config.home_dir() / "state").mkdir(parents=True, exist_ok=True)
        cfg = tmp_path / "c.yaml"
        cfg.write_text("nextcloud: {remote: nc}\n", encoding="utf-8")
        return Config.load(cfg).transcription

    def test_per_run_only(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AUDIO_TO_INSIGHT_ENGINE", raising=False)
        assert self._load(tmp_path, monkeypatch).force_engine == "auto"
        monkeypatch.setenv("AUDIO_TO_INSIGHT_ENGINE", "omni")
        assert self._load(tmp_path, monkeypatch).force_engine == "omni"

    def test_bad_value_stops_the_run(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUDIO_TO_INSIGHT_ENGINE", "fastconformer")
        with pytest.raises(ConfigError):
            self._load(tmp_path, monkeypatch)

    def test_command_line_sets_it_for_this_run(self, monkeypatch):
        from audio_to_insight import __main__ as cli

        # setenv, not delenv: monkeypatch then removes what the command line
        # sets, so it cannot leak into later tests.
        monkeypatch.setenv("AUDIO_TO_INSIGHT_ENGINE", "auto")
        monkeypatch.setenv("AUDIO_TO_INSIGHT_CONFIG", "/nonexistent/config.yaml")
        assert cli.main(["--engine", "omni", "--wer"]) == 2  # no config: stops
        import os

        assert os.environ["AUDIO_TO_INSIGHT_ENGINE"] == "omni"


# -- end to end through process_one -----------------------------------------------


def _engine_ran(monkeypatch, engine):
    """The world fixture's fake transcription, as if `engine` had run."""
    inner = transcribe.run

    def transcribed(audio, out, **kwargs):
        result = inner(audio, out, **kwargs)
        for name in ("REC001.srt", "REC001.txt", ".stages.json"):
            (out / name).write_text("x", encoding="utf-8")
        result.engine = engine
        result.engine_device = "cpu" if engine == "whisperx" else "mps"
        return result

    monkeypatch.setattr(transcribe, "run", transcribed)


def _uploaded_names(w, monkeypatch):
    """What goes to AI_Backup: the local file names at upload time."""
    names: list[str] = []

    def upload_dir(local, remote, exclude=None):
        w.calls.append(("dir", remote))
        names.extend(sorted(p.name for p in local.iterdir() if p.is_file()))

    monkeypatch.setattr(nextcloud, "upload_dir", upload_dir)
    return names


class TestPipeline:
    def test_auto_run_names_whisper_output_w(self, world, monkeypatch):  # noqa: F811
        _engine_ran(monkeypatch, "whispermlx")
        names = _uploaded_names(world, monkeypatch)
        assert run(world) == pipeline.DONE_NOW
        for name in (
            "REC001.w.json",
            "REC001.w.srt",
            "REC001.w.txt",
            ".stages.w.json",
            "REC001_transcript.w.docx",
        ):
            assert name in names
        assert not {"REC001.json", "REC001.txt", DOCX} & set(names)
        assert ("file", f"{WORKING}/{DOCX}", True) in world.calls  # plain name
        assert ("file", f"{BACKUP}/{W}", True) in world.calls

    def test_auto_run_skips_a_recording_omnilingual_did(self, world):  # noqa: F811
        world.folders[BACKUP] = {OM: entry(), "REC001_transcript.om.docx": entry()}
        assert run(world) == pipeline.ALREADY_DONE
        assert world.calls == []

    def test_forced_omni_on_a_whisper_recording(self, world, monkeypatch):  # noqa: F811
        """The test case: a recording Whisper already did, run again with
        Omnilingual. Its files go next to Whisper's in AI_Backup, the
        reviewer's transcript in Working_On is left alone."""
        world.config.transcription.force_engine = "omni"
        world.folders[BACKUP] = {
            LEGACY: entry(),
            DOCX: entry(),
            "REC001.json": entry(size=5, sha1="dd"),
        }
        world.folders[WORKING] = {DOCX: entry(), AUDIO: entry(size=9, sha1="cc")}
        _engine_ran(monkeypatch, "omnilingual")
        names = _uploaded_names(world, monkeypatch)
        assert run(world) == pipeline.DONE_NOW
        assert "REC001_transcript.om.docx" in names and "REC001.om.json" in names
        assert working_on_writes(world) == []  # one transcript per reviewer
        assert ("file", f"{BACKUP}/{OM}", True) in world.calls
        assert ("file", f"{BACKUP}/{W}", True) not in world.calls

    def test_forced_omni_twice_is_done_the_second_time(self, world):  # noqa: F811
        world.config.transcription.force_engine = "omni"
        world.folders[BACKUP] = {W: entry(), OM: entry()}
        assert run(world) == pipeline.ALREADY_DONE

    def test_forced_whisper_on_an_omnilingual_recording(self, world, monkeypatch):  # noqa: F811
        world.config.transcription.force_engine = "whisper"
        world.folders[BACKUP] = {OM: entry()}
        _engine_ran(monkeypatch, "whispermlx")
        names = _uploaded_names(world, monkeypatch)
        assert run(world) == pipeline.DONE_NOW
        assert "REC001_transcript.w.docx" in names
        assert ("file", f"{BACKUP}/{W}", True) in world.calls

    def test_forced_engine_reaches_transcription(self, world, monkeypatch):  # noqa: F811
        world.config.transcription.force_engine = "omni"
        asked = {}
        inner = transcribe.run

        def transcribed(audio, out, **kwargs):
            asked.update(kwargs)
            return inner(audio, out, **kwargs)

        monkeypatch.setattr(transcribe, "run", transcribed)
        run(world)
        assert asked["engine"] == "omnilingual"

    def test_omnilingual_falling_back_is_filed_as_whisper(self, world, monkeypatch):  # noqa: F811
        """What made the files names them: Omnilingual failed, whispermlx
        transcribed, so .w, and the Whisper marker."""
        world.config.transcription.force_engine = "omni"
        _engine_ran(monkeypatch, "whispermlx")
        names = _uploaded_names(world, monkeypatch)
        assert run(world) == pipeline.DONE_NOW
        assert "REC001_transcript.w.docx" in names
        assert ("file", f"{BACKUP}/{W}", True) in world.calls

    def test_dry_run_with_forced_engine(self, world):  # noqa: F811
        world.config.transcription.force_engine = "omni"
        world.folders[BACKUP] = {LEGACY: entry()}
        assert run(world, dry_run=True) == pipeline.WOULD_PROCESS
        world.config.transcription.force_engine = "auto"
        assert run(world, dry_run=True) == pipeline.ALREADY_DONE

    def test_old_outbox_entry_is_uploaded_as_whisper(self, world, monkeypatch):  # noqa: F811
        """A transcript kept by a refused upload before families existed:
        plain names, no family in its record. Uploaded as Whisper's."""
        out = pipeline.local_output_dir(world.config, world.project, world.remote)
        out.mkdir(parents=True)
        (out / AUDIO).write_bytes(b"audio")
        (out / DOCX).write_bytes(b"docx")
        state.mark_complete(
            out,
            source_file="ID1/REC001.m4a",
            outputs=[AUDIO, DOCX],
            model="large-v3",
            compute_type="float16",
            language="de",
            duration_seconds=1.0,
            wall_seconds=1.0,
            uploaded=False,
            extra={"audio_file": AUDIO},
        )
        assert run(world) == pipeline.DONE_NOW
        assert ("file", f"{WORKING}/{DOCX}", True) in world.calls
        assert ("file", f"{BACKUP}/{W}", True) in world.calls
        assert [c for c in world.calls if c[0] == "download"] == []


# -- make wer: one row per engine --------------------------------------------------


def test_wer_pairs_each_engines_transcript():
    found = wer.pairs(
        [{"Path": "ID1/R/R_transcript_CORRECTED.docx"}],
        [
            {"Path": "ID1/R/R_transcript.w.docx"},
            {"Path": "ID1/R/R_transcript.om.docx"},
            {"Path": "ID1/R/R.w.json"},
        ],
    )
    assert [(p["machine"], p["engine"]) for p in found] == [
        ("ID1/R/R_transcript.om.docx", "om"),
        ("ID1/R/R_transcript.w.docx", "w"),
    ]


def test_wer_old_plain_docx_is_whisper():
    (pair,) = wer.pairs(
        [{"Path": "ID1/R/R_transcript_CORRECTED.docx"}],
        [{"Path": "ID1/R/R_transcript.docx"}],
    )
    assert pair["engine"] == "w"


def test_wer_csv_has_an_engine_column():
    assert "engine" in wer.COLUMNS
    json.dumps(wer.COLUMNS)


def test_forced_engine_failing_never_replaces_the_other_engines_files(
    world,  # noqa: F811
    monkeypatch,
):
    """Forced Omnilingual could not run and Whisper stepped in, but Whisper
    already did this recording: nothing is uploaded, the reason is noted."""
    world.config.transcription.force_engine = "omni"
    world.folders[BACKUP] = {W: entry(), "REC001_transcript.w.docx": entry()}
    _engine_ran(monkeypatch, "whispermlx")
    assert run(world) == pipeline.FAILED
    assert [c for c in world.calls if c[0] in ("dir", "file")] == []
    from test_no_overwrite import FAILED as FAILED_NOTE

    note = json.loads(world.notes[FAILED_NOTE])
    assert "omni was forced but could not transcribe" in note["last_error"]
    # A normal run is not held up: the recording counts as done.
    world.config.transcription.force_engine = "auto"
    assert run(world) == pipeline.ALREADY_DONE


def test_reviewer_note_names_the_working_on_file(tmp_path):
    """The DOCX is written as REC001_transcript.w.docx, but the reviewer gets
    REC001_transcript.docx: the note must ask for REC001_transcript_CORRECTED."""
    from docx import Document

    from audio_to_insight import docx_export

    data = tmp_path / "t.json"
    data.write_text(json.dumps({"language": "de", "segments": []}), encoding="utf-8")
    out = docx_export.write(
        data,
        tmp_path / "REC001_transcript.w.docx",
        reviewer_name="REC001_transcript.docx",
    )
    text = "\n".join(p.text for p in Document(str(out)).paragraphs)
    assert "REC001_transcript_CORRECTED.docx" in text
    assert ".w_CORRECTED" not in text


def test_pipeline_asks_for_the_working_on_name(world, monkeypatch):  # noqa: F811
    from audio_to_insight import docx_export

    seen = {}
    plain = docx_export.write

    def write(json_path, docx_path, **kwargs):
        seen.update(kwargs)
        return plain(json_path, docx_path, **kwargs)

    monkeypatch.setattr(docx_export, "write", write)
    assert run(world) == pipeline.DONE_NOW
    assert seen["reviewer_name"] == DOCX


def test_forced_omni_never_transcribes_with_whisper_when_whisper_is_done(
    world,  # noqa: F811
    monkeypatch,
):
    """Whisper's output exists already: a failing forced Omnilingual is not
    followed by a Whisper transcription that would only be thrown away."""
    world.config.transcription.force_engine = "omni"
    world.folders[BACKUP] = {W: entry()}
    asked = {}
    inner = transcribe.run

    def transcribed(audio, out, **kwargs):
        asked.update(kwargs)
        return inner(audio, out, **kwargs)

    monkeypatch.setattr(transcribe, "run", transcribed)
    run(world)
    assert asked["allow_fallback"] is False


def test_forced_omni_may_fall_back_on_a_new_recording(world, monkeypatch):  # noqa: F811
    world.config.transcription.force_engine = "omni"
    asked = {}
    inner = transcribe.run

    def transcribed(audio, out, **kwargs):
        asked.update(kwargs)
        return inner(audio, out, **kwargs)

    monkeypatch.setattr(transcribe, "run", transcribed)
    run(world)
    assert asked["allow_fallback"] is True


def test_marker_records_the_reviewers_docx(world, monkeypatch):  # noqa: F811
    """make wer pairs the correction with the DOCX the reviewer was given."""
    from audio_to_insight import state

    _engine_ran(monkeypatch, "whispermlx")
    assert run(world) == pipeline.DONE_NOW
    record = state.read_sentinel(
        pipeline.local_output_dir(world.config, world.project, world.remote)
    )
    given = record["working_on_docx"]
    assert given["name"] == "REC001_transcript.w.docx" and len(given["sha1"]) == 40


def test_marker_says_when_the_reviewer_keeps_an_earlier_docx(world, monkeypatch):  # noqa: F811
    from audio_to_insight import state

    world.config.transcription.force_engine = "omni"
    world.folders[BACKUP] = {W: entry(), DOCX: entry()}
    world.folders[WORKING] = {DOCX: entry(sha1="edited")}
    _engine_ran(monkeypatch, "omnilingual")
    assert run(world) == pipeline.DONE_NOW
    record = state.read_sentinel(
        pipeline.local_output_dir(world.config, world.project, world.remote)
    )
    assert record["working_on_docx"] is None

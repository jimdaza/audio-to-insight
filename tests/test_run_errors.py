"""A run that cannot reach Nextcloud, or is stopped with Ctrl+C, ends with
one clear line, not a Python traceback (2026-10-29: a scheduled run would
have logged one every hour while the Mac was offline)."""

from __future__ import annotations

import logging

import pytest

from audio_to_insight import nextcloud, pipeline


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(
        pipeline.Config, "load", classmethod(lambda cls, *a, **k: object())
    )
    monkeypatch.setattr(pipeline, "_setup_file_logging", lambda config: None)

    def with_error(error):
        def fail(config, dry_run=False, **only):
            raise error

        monkeypatch.setattr(pipeline, "run_once", fail)
        return pipeline.run()

    return with_error


def test_no_nextcloud_is_one_line(run, caplog):
    with caplog.at_level(logging.ERROR):
        assert (
            run(
                nextcloud.NextcloudError(
                    "Cannot reach Nextcloud. Is this Mac on the network"
                )
            )
            == 3
        )
    assert "Cannot reach Nextcloud" in caplog.text
    assert "Traceback" not in caplog.text


def test_ctrl_c_is_one_line(run, caplog):
    with caplog.at_level(logging.WARNING):
        assert run(KeyboardInterrupt()) == 130
    assert "Stopped (Ctrl+C or a stop request). Nothing is lost" in caplog.text


def test_a_read_only_violation_is_never_softened(run):
    with pytest.raises(nextcloud.ReadOnlyViolation):
        run(nextcloud.ReadOnlyViolation("a write into Recordings"))

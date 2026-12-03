"""The reviewer's audio copy is copied on the server (owner's decision,
2026-10-16): Working_On gets it from Recordings without the laptop uploading
it again. Only a copy: the recording is never moved, renamed or deleted, and
an audio copy already in Working_On is left as it is, unless it is empty,
and every copy is checked by its size (found on the Mac, 2026-11-02: a copy
that left 0 bytes, kept for ever).
"""

from __future__ import annotations

import pytest
from test_local_folder import PROJECT, RCLONE, mac, run_once, tree  # noqa: F401
from test_no_overwrite import (  # noqa: F401
    AUDIO,
    BACKUP,
    WORKING,
    entry,
    run,
    world,
)

from audio_to_insight import nextcloud, pipeline


def _rclone_calls(monkeypatch):
    calls: list[list[str]] = []

    def run_(args, timeout=600, input_text=None):
        nextcloud._check_write(args)
        calls.append(args)

    monkeypatch.setattr(nextcloud, "_run", run_)
    return calls


def test_it_is_a_copy_that_keeps_what_is_there(monkeypatch):
    calls = _rclone_calls(monkeypatch)
    nextcloud.copy_on_server(
        "nc:S/Recordings/ID1/R.m4a", "nc:S/Transcriptions/Working_On/ID1/R/R.m4a"
    )
    assert calls == [
        [
            "copyto",
            "--ignore-existing",
            "nc:S/Recordings/ID1/R.m4a",
            "nc:S/Transcriptions/Working_On/ID1/R/R.m4a",
        ]
    ]


def test_it_never_writes_into_recordings(monkeypatch):
    _rclone_calls(monkeypatch)
    monkeypatch.setattr(nextcloud, "_READ_ONLY", {"nc:s/recordings"})
    with pytest.raises(nextcloud.ReadOnlyViolation):
        nextcloud.copy_on_server("nc:S/Working_On/R.m4a", "nc:S/Recordings/ID1/R.m4a")
    # Reading from Recordings is what it is for.
    nextcloud.copy_on_server("nc:S/Recordings/ID1/R.m4a", "nc:S/Working_On/R.m4a")


def _uploads(w):
    return [c for c in w.calls if c[0] == "file" and c[1].endswith(AUDIO)]


def test_a_failed_server_copy_uploads_instead(world, monkeypatch):  # noqa: F811
    def refused(src, dst, size=None):
        raise nextcloud.NextcloudError("rclone: copy failed")

    monkeypatch.setattr(nextcloud, "copy_on_server", refused)
    assert run(world) == pipeline.DONE_NOW
    assert _uploads(world) == [("file", f"{WORKING}/{AUDIO}", False)]


def test_a_replaced_recording_is_not_copied(world):  # noqa: F811
    world.remote.size = 99  # not the bytes this machine transcribed
    assert run(world) == pipeline.DONE_NOW
    assert [c for c in world.calls if c[0] == "copy"] == []
    assert _uploads(world) == [("file", f"{WORKING}/{AUDIO}", False)]


# test_local_folder's skip mark does not travel with its imported fixture.
@pytest.mark.skipif(not RCLONE, reason="rclone is not installed")
def test_on_a_real_folder(mac, caplog):  # noqa: F811
    recordings = tree(mac / "Recordings")
    run_once()
    assert "uploading it instead" not in caplog.text  # the copy itself worked
    working = mac / "Transcriptions" / "Working_On" / "ID1" / "REC001"
    assert (working / "REC001.m4a").read_bytes() == b"interview audio"
    assert tree(mac / "Recordings") == recordings  # still there, unchanged
    (working / "REC001.m4a").write_bytes(b"kept")
    nextcloud.copy_on_server(
        f"nc:{PROJECT}/Recordings/ID1/REC001.m4a",
        f"nc:{PROJECT}/Transcriptions/Working_On/ID1/REC001/REC001.m4a",
    )
    assert (working / "REC001.m4a").read_bytes() == b"kept"
    # The size check, with the real rclone.
    audio = f"nc:{PROJECT}/Transcriptions/Working_On/ID1/REC001/REC001.m4a"
    assert nextcloud.remote_size(audio) == len(b"kept")
    assert nextcloud.remote_size(audio + ".missing") is None
    (working / "REC001.m4a").write_bytes(b"")
    assert nextcloud.remote_size(audio) == 0


def test_a_copy_that_left_an_empty_file_is_uploaded_over(world):  # noqa: F811
    """Found on the Mac (2026-11-02): the reviewer's audio was a 0-byte file
    under the right name, and "keep what is there" would have kept it."""
    world.copy_leaves = 0
    assert run(world) == pipeline.DONE_NOW
    assert _uploads(world) == [("file", f"{WORKING}/{AUDIO}", True)]
    assert world.sizes[f"{WORKING}/{AUDIO}"] == len(b"audio")


def test_after_one_empty_copy_the_run_uploads_directly(world):  # noqa: F811
    """DKFZ's Nextcloud left 0 bytes: the rest of the run does not make an
    empty copy first each time."""
    world.copy_leaves = 0
    assert run(world) == pipeline.DONE_NOW
    assert pipeline._SERVER_COPY["works"] is False
    world.sizes.clear()
    world.calls.clear()
    world.folders[BACKUP] = None
    world.folders[WORKING] = None
    assert run(world) == pipeline.DONE_NOW
    assert [c for c in world.calls if c[0] == "copy"] == []
    assert _uploads(world) == [("file", f"{WORKING}/{AUDIO}", False)]


def test_an_empty_copy_from_an_earlier_run_is_replaced(world):  # noqa: F811
    world.sizes[f"{WORKING}/{AUDIO}"] = 0
    assert run(world) == pipeline.DONE_NOW
    assert [c for c in world.calls if c[0] == "copy"] == []
    assert _uploads(world) == [("file", f"{WORKING}/{AUDIO}", True)]
    assert world.sizes[f"{WORKING}/{AUDIO}"] == len(b"audio")


def test_another_file_under_the_audio_name_is_left(world, caplog):  # noqa: F811
    world.sizes[f"{WORKING}/{AUDIO}"] = 12345
    assert run(world) == pipeline.DONE_NOW
    assert [c for c in world.calls if c[0] == "copy"] == _uploads(world) == []
    assert "left as it is" in caplog.text


def test_an_audio_copy_still_wrong_is_not_marked_done(world, monkeypatch):  # noqa: F811
    """The upload went through but the file is still not the recording's
    size: not complete, so the next run tries again."""
    world.copy_leaves = 0
    monkeypatch.setattr(
        nextcloud,
        "upload_file",
        lambda local, r, overwrite: world.calls.append(("file", r, overwrite)),
    )
    assert run(world) == pipeline.WAITING_UPLOAD

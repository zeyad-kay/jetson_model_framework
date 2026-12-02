"""The dashboard's view of a session (dashboard/server.py, Sessions): its state from the done
markers, what it waits for, and the problems the markers report."""

from pathlib import Path

import pytest

from conftest import make_session
from dashboard.server import Sessions
from dashboard_helpers import OUTPUTS, RECORDINGS, SERVICES, age_everything, mark, touch


@pytest.fixture
def sessions(tmp_path: Path) -> Sessions:
    return Sessions(tmp_path, live_window=60)


def test_a_new_session_is_recording(tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    touch(s, "audio/audio.pcm")
    summary = sessions.summary(s)
    assert summary["state"] == "recording" and summary["live"]
    assert summary["waiting"] == ["audio recording", "video recording", "transcription", "extraction",
                                  "wound detection"]
    assert summary["problems"] == []


def test_once_the_recordings_are_marked_it_is_processing_until_every_output_is(
        tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    touch(s, "transcript/segments.json")
    for rel in RECORDINGS:
        mark(s, rel)
    assert sessions.summary(s)["state"] == "processing"
    mark(s, OUTPUTS[0])
    mark(s, OUTPUTS[2])
    summary = sessions.summary(s)
    assert summary["state"] == "processing" and summary["waiting"] == ["extraction"]
    mark(s, OUTPUTS[1])
    summary = sessions.summary(s)
    assert summary["state"] == "done" and not summary["live"] and summary["waiting"] == []


def test_only_the_services_the_session_is_for_are_waited_for(tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=["asr_service"])
    for rel in RECORDINGS:
        mark(s, rel)
    mark(s, "transcript/segments.json")
    assert sessions.summary(s)["state"] == "done"


def test_a_session_json_without_a_services_list_waits_for_every_service(
        tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1")  # no "services"
    for rel in RECORDINGS:
        mark(s, rel)
    mark(s, "transcript/segments.json")
    assert sessions.summary(s)["waiting"] == ["extraction", "wound detection"]


def test_a_session_nothing_changed_in_for_the_live_window_is_stalled(
        tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    for rel in RECORDINGS:
        mark(s, rel)
    touch(s, "transcript/segments.json")
    age_everything(s, 120)
    summary = sessions.summary(s)
    assert summary["state"] == "stalled" and not summary["live"]
    assert summary["waiting"] == ["transcription", "extraction", "wound detection"]


def test_markers_that_arent_ok_are_problems(tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    mark(s, "audio/audio.pcm", "aborted")
    mark(s, "video/video.ts")
    mark(s, "transcript/segments.json", "failed")
    mark(s, "extractions/extractions", "abandoned")
    mark(s, "video/wounds")
    summary = sessions.summary(s)
    assert summary["state"] == "done"  # ended, but not cleanly
    assert summary["problems"] == [
        {"what": "audio recording", "status": "aborted"},
        {"what": "transcription", "status": "failed"},
        {"what": "extraction", "status": "abandoned"},
    ]


def test_only_directories_with_session_json_are_sessions(tmp_path: Path, sessions: Sessions) -> None:
    make_session(tmp_path, "s1")
    (tmp_path / "not_a_session" / "audio").mkdir(parents=True)
    assert [s["id"] for s in sessions.list()] == ["s1"]
    assert sessions.directory("s1") is not None
    assert sessions.directory("not_a_session") is None


def test_the_etag_changes_with_the_state_and_problems(tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=["asr_service"])
    for rel in RECORDINGS:
        mark(s, rel)
    _, processing = sessions.detail(s)
    mark(s, "transcript/segments.json")
    _, done = sessions.detail(s)
    mark(s, "transcript/segments.json", "failed")
    _, failed = sessions.detail(s)
    assert len({processing, done, failed}) == 3

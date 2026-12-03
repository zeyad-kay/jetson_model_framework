"""The sync agent's view of a session (sync_agent/sessions.py, Sessions): its state from the done
markers, what it waits for, and the problems the markers report."""

import json
from pathlib import Path

import pytest

from conftest import make_session
from sync_agent.sessions import Sessions
from sync_helpers import OUTPUTS, RECORDINGS, SERVICES, age_everything, mark, touch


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


def test_the_detail_carries_the_extraction_files_as_written(tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    assert sessions.detail(s)[0]["extractions"] == {}
    (s / "extractions" / "vital_signs.json").write_text(json.dumps([{"segment": 0, "extractions": []}]))
    (s / "extractions" / "progress.json").write_text(json.dumps({"segment": 0, "end": 4.2}))
    (s / "extractions" / "notes.txt").write_text("not JSON output")
    mark(s, "extractions/extractions")
    detail, _ = sessions.detail(s)
    assert detail["extractions"] == {"progress": {"segment": 0, "end": 4.2},
                                     "vital_signs": [{"segment": 0, "extractions": []}]}
    assert detail["has_epcr"]


def test_the_etag_changes_with_the_extractions(tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    _, before = sessions.detail(s)
    (s / "extractions" / "vital_signs.json").write_text("[]")
    _, after = sessions.detail(s)
    assert before != after and sessions.detail(s)[1] == after


def test_the_etag_is_the_same_in_another_run(tmp_path: Path, sessions: Sessions) -> None:
    """A restarted agent mustn't push every session again: the ETag depends only on the files."""
    import subprocess
    import sys

    s = make_session(tmp_path, "s1", services=SERVICES)
    (s / "extractions" / "vital_signs.json").write_text("[]")
    _, etag = sessions.detail(s)
    code = ("import sys; from pathlib import Path; from sync_agent.sessions import Sessions; "
            f"print(Sessions(Path({str(tmp_path)!r}), 60).detail(Path({str(s)!r}))[1])")
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           cwd=Path(__file__).resolve().parents[3]).stdout.strip()
    assert other == etag


def test_only_sessions_within_max_age_are_listed_newest_first(tmp_path: Path, sessions: Sessions) -> None:
    make_session(tmp_path, "old", age=3600)
    make_session(tmp_path, "older", age=7200)
    make_session(tmp_path, "new", age=10)
    assert [p.name for p in sessions.directories()] == ["new", "old", "older"]
    assert [p.name for p in sessions.directories(max_age=600)] == ["new"]

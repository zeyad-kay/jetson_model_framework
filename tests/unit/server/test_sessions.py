"""The server's sessions (server/sessions.py): Session writes session.json and marks its
recordings complete; SessionManager runs them (one active at a time), exports them in the
background, and deals with what the last run left (abort_unfinished, unexported)."""

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Optional

import pytest

from common.io import done_marker
from server import sessions as server_sessions
from server.converters import AudioDecoder
from server.sessions import NotActive, Session, SessionManager
from server.uploads import UploadStore


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def manager(sessions_dir: Path, resume_window: float = 0.0) -> SessionManager:
    """A SessionManager for sessions_dir, not opened: for its methods on what is on disk."""
    return SessionManager(sessions_dir, 16000, [], resume_window=resume_window)


def abort_unfinished(sessions_dir: Path) -> list[str]:
    """What SessionManager.open() does first with the sessions saved in sessions_dir."""
    sessions = manager(sessions_dir)
    return sessions.abort_unfinished(sessions.saved_sessions())


def unexported(sessions_dir: Path) -> list[str]:
    """The ids of the sessions in sessions_dir that SessionManager.open() would export."""
    sessions = manager(sessions_dir)
    return [session.id for session in sessions.unexported(sessions.saved_sessions())]


def resumable(sessions_dir: Path, resume_window: float) -> Optional[Session]:
    """The session in sessions_dir SessionManager.open() would carry on with."""
    sessions = manager(sessions_dir, resume_window)
    return sessions.resumable(sessions.saved_sessions())


def store(upload_store: UploadStore, position: int, data: bytes) -> None:
    """Stores `data` at `position` in a session's upload store, as the API does."""
    path = upload_store.temppath()
    path.write_bytes(data)
    upload_store.persist(position, path)


@pytest.fixture(autouse=True)
def fake_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    # The audio "decoder" copies the uploaded bytes to audio.pcm as they are.
    monkeypatch.setattr(AudioDecoder, "decoder_cmd", staticmethod(lambda rate: ["cat"]))


def test_a_new_session_has_session_json_naming_its_services(tmp_path: Path) -> None:
    session = Session.create(tmp_path, 16000, services=["asr_service", "video_service"])
    info = read(session.path / "session.json")
    assert info["id"] == session.id and info["created"]
    assert info["services"] == ["asr_service", "video_service"]
    assert all((session.path / sub).is_dir() for sub in ("audio", "transcript", "video", "extractions"))
    assert "services" not in read(Session.create(tmp_path, 16000).path / "session.json")


def test_stop_marks_both_recordings_complete_before_it_returns(tmp_path: Path) -> None:
    session = Session.create(tmp_path, 16000)
    session.start()
    session.stop()
    # Even though nothing was uploaded: the services stop waiting for the files.
    assert read(done_marker(session.audio_pcm)) == {"status": "ok"}
    assert read(done_marker(session.video_ts)) == {"status": "ok"}
    session.stop()  # twice is fine
    assert read(done_marker(session.audio_pcm)) == read(done_marker(session.video_ts)) == {"status": "ok"}


def test_stop_ends_each_recording_with_what_was_uploaded(tmp_path: Path) -> None:
    session = Session.create(tmp_path, 16000)
    session.start()
    store(session.audio, 0, b"abc")
    session.stop()
    assert read(done_marker(session.audio_pcm)) == read(done_marker(session.video_ts)) == {"status": "ok"}
    assert session.audio_aac.read_bytes() == session.audio_pcm.read_bytes() == b"abc"
    assert not session.video_ts.exists()  # no chunk came: the video service never sees an empty file


def test_a_session_stopped_without_being_started_is_still_marked_complete(tmp_path: Path) -> None:
    session = Session.create(tmp_path, 16000)
    session.stop()
    assert done_marker(session.audio_pcm).exists() and done_marker(session.video_ts).exists()


def test_abort_unfinished_marks_the_recordings_a_previous_run_left_unfinished(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="server.sessions")
    cut_off = Session.create(tmp_path, 16000)  # the server died while recording it
    cut_off.audio_pcm.write_bytes(b"\0" * 100)
    half = Session.create(tmp_path, 16000)  # died between the two markers
    from common.io import write_done
    write_done(half.audio_pcm)
    stopped = Session.create(tmp_path, 16000)
    stopped.stop()
    leftovers = [cut_off.audio_dir / ".incoming-abc", cut_off.video_dir / ".incoming-def",  # being received
                 cut_off.video_dir / ".remux-000003.ts"]  # being remuxed
    for leftover in leftovers:
        leftover.write_bytes(b"x")
    (tmp_path / "before_session_json" / "audio").mkdir(parents=True)

    assert abort_unfinished(tmp_path) == sorted([cut_off.id, half.id])
    assert read(done_marker(cut_off.audio_pcm)) == read(done_marker(cut_off.video_ts)) == {"status": "aborted"}
    assert read(done_marker(half.audio_pcm)) == {"status": "ok"}
    assert read(done_marker(half.video_ts)) == {"status": "aborted"}
    assert read(done_marker(stopped.audio_pcm)) == read(done_marker(stopped.video_ts)) == {"status": "ok"}
    assert not any(leftover.exists() for leftover in leftovers)
    assert not any((tmp_path / "before_session_json").rglob("*.done"))
    assert f"session {cut_off.id} was left recording by a previous run" in caplog.text
    assert abort_unfinished(tmp_path) == []  # nothing left to mark
    assert abort_unfinished(tmp_path / "missing") == []


def test_the_server_marks_unfinished_recordings_when_it_starts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    left = Session.create(tmp_path, 16000)
    sessions = SessionManager(tmp_path, 16000, [])
    with sessions:
        assert read(done_marker(left.audio_pcm)) == read(done_marker(left.video_ts)) == {"status": "aborted"}


def recorded(sessions_dir: Path, name: str, audio: Optional[bytes] = b"pcm", video: Optional[bytes] = b"ts",
             marked: bool = True, exported: Iterable[str] = ()) -> Path:
    """A session directory whose recordings hold `audio` / `video` (None: no file), marked complete
    if `marked`, with the exports named in `exported` ("audio.mp3", "video.mp4")."""
    from conftest import make_session

    directory = make_session(sessions_dir, name)
    for rel, data in (("audio/audio.pcm", audio), ("video/video.ts", video)):
        if data is not None:
            (directory / rel).write_bytes(data)
        if marked:
            (directory / f"{rel}.done").write_text('{"status": "ok"}')
    for name in exported:
        (directory / ("audio" if name.endswith("mp3") else "video") / name).write_bytes(b"x")
    return directory


def test_unexported_finds_complete_recordings_without_their_export(tmp_path: Path) -> None:
    recorded(tmp_path, "both_missing")
    recorded(tmp_path, "video_missing", exported=["audio.mp3"])
    recorded(tmp_path, "exported", exported=["audio.mp3", "video.mp4"])
    recorded(tmp_path, "still_recording", marked=False)
    recorded(tmp_path, "nothing_published", audio=b"", video=None)
    (tmp_path / "not_a_session" / "audio").mkdir(parents=True)
    assert unexported(tmp_path) == ["both_missing", "video_missing"]
    assert unexported(tmp_path / "missing") == []


def test_export_converts_both_recordings_and_can_skip_existing_exports(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, Optional[int]]] = []
    monkeypatch.setattr(server_sessions, "pcm_to_mp3", lambda src, dst, rate, log: calls.append((dst.name, rate)) or True)  # type: ignore[func-returns-value]
    monkeypatch.setattr(server_sessions, "ts_to_mp4", lambda src, dst, log: calls.append((dst.name, None)) or False)  # type: ignore[func-returns-value]
    directory = recorded(tmp_path, "s1", exported=["audio.mp3"])
    session = Session.load(directory, 16000)
    assert session.export() is False  # the video failed, but the audio was still tried
    assert calls == [("audio.mp3", 16000), ("video.mp4", None)]
    calls.clear()
    assert session.export(skip_existing=True) is False
    assert calls == [("video.mp4", None)]


@pytest.fixture
def sessions(tmp_path: Path) -> Iterator[SessionManager]:
    s = SessionManager(tmp_path, 16000, [])
    yield s
    s._exporter.shutdown(wait=False, cancel_futures=True)


def test_stop_returns_before_the_export_and_it_runs_in_the_background(
        sessions: SessionManager, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    release = threading.Event()
    exported: list[tuple[str, str]] = []

    def slow_export(session: Session, skip_existing: bool = False) -> bool:
        release.wait(5)
        exported.append((session.id, threading.current_thread().name))
        return True

    monkeypatch.setattr(Session, "export", slow_export)
    session = sessions.start()
    assert sessions.stop(session.id) is session  # returns while the export waits
    assert done_marker(session.audio_pcm).exists() and done_marker(session.video_ts).exists()
    assert exported == []
    release.set()
    sessions._exporter.shutdown(wait=True)
    assert exported[0][0] == session.id and exported[0][1].startswith("export")


def test_a_failing_export_is_logged_and_doesnt_fail_the_stop(
        sessions: SessionManager, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def broken(session: Session, skip_existing: bool = False) -> bool:
        raise OSError("disk full")

    monkeypatch.setattr(Session, "export", broken)
    session = sessions.start()
    sessions.stop(session.id)  # queues the export once both recordings are finished
    sessions._exporter.shutdown(wait=True)
    assert f"exporting session {session.id} failed" in caplog.text


def test_open_exports_what_a_previous_run_left_unexported(
        tmp_path: Path, sessions: SessionManager, monkeypatch: pytest.MonkeyPatch) -> None:
    cut_off = recorded(tmp_path, "cut_off", marked=False)  # abort_unfinished marks it first
    half = recorded(tmp_path, "half", exported=["audio.mp3"])
    recorded(tmp_path, "done", exported=["audio.mp3", "video.mp4"])
    exported: list[tuple[str, bool]] = []
    monkeypatch.setattr(Session, "export",
                        lambda session, skip_existing=False: exported.append((session.id, skip_existing)) or True)  # type: ignore[func-returns-value]
    sessions.open()
    sessions._exporter.shutdown(wait=True)  # every queued export done
    assert sorted(exported) == [(cut_off.name, True), (half.name, True)]


def test_close_finishes_the_export_under_way_and_drops_the_queued_ones(
        tmp_path: Path, sessions: SessionManager, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    for name in ("a", "b", "c"):
        recorded(tmp_path, name)
    started, release = threading.Event(), threading.Event()
    exported: list[str] = []

    def slow_export(session: Session, skip_existing: bool = False) -> bool:
        started.set()
        release.wait(5)
        exported.append(session.id)
        return True

    monkeypatch.setattr(Session, "export", slow_export)
    sessions.open()
    assert started.wait(5)
    threading.Timer(0.1, release.set).start()
    sessions.close()
    assert exported == ["a"]  # b and c are left for the next start


def test_get_finds_every_session_of_this_run(sessions: SessionManager) -> None:
    first = sessions.start()
    second = sessions.start()  # ends the first
    assert sessions.get(first.id) is first and sessions.get(second.id) is second
    assert sessions.get("nosuchid") is None


def test_closing_ends_the_active_session_and_leaves_its_export(
        sessions: SessionManager, monkeypatch: pytest.MonkeyPatch) -> None:
    exported: list[str] = []
    monkeypatch.setattr(Session, "export",
                        lambda session, skip_existing=False: exported.append(session.id) or True)  # type: ignore[func-returns-value]
    session = sessions.start()
    store(session.audio, 0, b"ab")
    sessions.close()
    assert read(done_marker(session.audio_pcm)) == read(done_marker(session.video_ts)) == {"status": "ok"}
    assert exported == []  # the next open() exports it


def test_only_the_active_session_can_be_stopped(sessions: SessionManager) -> None:
    with pytest.raises(NotActive):
        sessions.stop("nosuchid")
    first = sessions.start()
    second = sessions.start()  # ends the first
    with pytest.raises(NotActive, match=f"session {first.id} isn't active; {second.id} is"):
        sessions.stop(first.id)
    assert sessions.stop(second.id) is second


def crashed(sessions_dir: Path, name: str, age: float, still: float) -> Path:
    """A session a run of the server died recording: created `age` seconds ago, its audio stored
    (audio.aac) and partly decoded (audio.pcm), last changed `still` seconds ago, nothing marked."""
    import os
    import time

    from conftest import make_session

    directory = make_session(sessions_dir, name, age=age)
    (directory / "audio" / "audio.aac").write_bytes(b"abcdef")
    (directory / "audio" / "audio.pcm").write_bytes(b"abc")
    then = time.time() - still
    for path in (directory / "audio" / "audio.aac", directory / "audio" / "audio.pcm"):
        os.utime(path, (then, then))
    return directory


def test_resumable_is_the_newest_session_if_it_was_left_recording_and_changed_lately(tmp_path: Path) -> None:
    import os
    import time

    from common.io import write_done

    older = crashed(tmp_path, "older", age=200, still=5)
    newest = crashed(tmp_path, "newest", age=100, still=5)
    resumed = resumable(tmp_path, 60)
    assert resumed is not None and resumed.path == newest  # only the newest can have been recording
    assert resumable(tmp_path, 0) is None  # never carry on
    then = time.time() - 120
    for path in newest.rglob("audio.*"):
        os.utime(path, (then, then))
    assert resumable(tmp_path, 60) is None  # still for too long
    resumed = resumable(tmp_path, 300)
    assert resumed is not None and resumed.path == newest
    write_done(newest / "audio" / "audio.pcm")
    assert resumable(tmp_path, 300) is None  # being stopped: not to carry on with
    assert older.exists() and resumable(tmp_path / "missing", 60) is None


def test_the_server_carries_on_with_the_session_it_died_recording(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="server")
    old = crashed(tmp_path, "old", age=7200, still=7000)
    cut = crashed(tmp_path, "cut", age=60, still=1)
    (cut / "audio" / ".incoming-abc").write_bytes(b"x")  # an upload cut off by the crash
    sessions = SessionManager(tmp_path, 16000, [], resume_window=60)
    sessions.open()
    try:
        session = sessions.get("cut")
        assert session is not None and session.audio.received() == 6
        assert not (cut / "audio" / ".incoming-abc").exists()
        store(session.audio, 6, b"gh")  # the client goes on from what the server holds
        assert sessions.stop("cut") is session
        assert read(done_marker(session.audio_pcm)) == read(done_marker(session.video_ts)) == {"status": "ok"}
        assert session.audio_pcm.read_bytes() == b"abcdefgh"
        assert read(done_marker(old / "audio" / "audio.pcm")) == {"status": "aborted"}
        assert "session cut was being recorded when the server stopped: carrying on with it" in caplog.text
    finally:
        sessions.close()

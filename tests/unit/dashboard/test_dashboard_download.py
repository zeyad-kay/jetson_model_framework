"""Downloading a session's recordings from the dashboard (dashboard/server.py): once it has
stopped recording, a zip of the exports (audio.mp3, video.mp4)."""

from pathlib import Path
from typing import Any

import pytest

from conftest import make_session
from dashboard.server import Sessions
from dashboard_helpers import RECORDINGS, SERVICES, mark


@pytest.fixture
def sessions(tmp_path: Path) -> Sessions:
    return Sessions(tmp_path, live_window=60)


def test_the_recordings_can_be_downloaded_once_the_session_has_stopped_recording(
        tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    (s / "audio" / "audio.mp3").write_bytes(b"mp3")  # as if exported, though recording hasn't stopped
    detail, _ = sessions.detail(s)
    assert detail["download"] is None and sessions.exports(s) == []
    for rel in RECORDINGS:
        mark(s, rel)
    detail, _ = sessions.detail(s)
    assert detail["download"] == {"url": "/api/sessions/s1/download", "files": ["audio.mp3"]}
    (s / "video" / "video.mp4").write_bytes(b"mp4")
    detail, _ = sessions.detail(s)
    assert detail["download"]["files"] == ["audio.mp3", "video.mp4"]


def test_a_session_stopped_without_exports_has_nothing_to_download(
        tmp_path: Path, sessions: Sessions) -> None:
    s = make_session(tmp_path, "s1", services=SERVICES)
    for rel in RECORDINGS:
        mark(s, rel)
    assert sessions.detail(s)[0]["download"] is None


def test_the_download_is_a_zip_of_the_exports(tmp_path: Path, sessions: Sessions) -> None:
    import io
    import zipfile

    from dashboard.server import write_zip

    s = make_session(tmp_path, "s1", services=SERVICES)
    for rel in RECORDINGS:
        mark(s, rel)
    (s / "audio" / "audio.mp3").write_bytes(b"a" * 100)
    (s / "video" / "video.mp4").write_bytes(b"v" * 200_000)

    class Unseekable(io.RawIOBase):  # like the socket the server writes to
        def __init__(self) -> None:
            self.data = bytearray()

        def writable(self) -> bool:
            return True

        def write(self, b: Any) -> int:  # type: ignore[override]
            self.data += b
            return len(b)

    out = Unseekable()
    write_zip(out, sessions.exports(s))  # type: ignore[arg-type]  # a raw stream, as the socket is
    with zipfile.ZipFile(io.BytesIO(bytes(out.data))) as zf:
        assert zf.namelist() == ["audio.mp3", "video.mp4"]
        assert zf.read("audio.mp3") == b"a" * 100 and zf.read("video.mp4") == b"v" * 200_000


def test_a_client_that_hangs_up_mid_response_is_not_an_error(tmp_path: Path, sessions: Sessions) -> None:
    """A browser drops an image it no longer wants (stepped past it before it loaded): the
    write fails with a broken pipe, which the handler absorbs instead of raising (the server
    would print a traceback for each)."""
    import io

    from dashboard.server import make_handler

    s = make_session(tmp_path, "s1", services=SERVICES)
    (s / "video" / "wounds").mkdir()
    (s / "video" / "wounds" / "000000.000.jpg").write_bytes(b"\xff\xd8" + b"x" * 1000 + b"\xff\xd9")

    class HungUp:  # the connection, as the request handler sees it
        def makefile(self, mode: str, bufsize: int = -1) -> io.BytesIO:
            return io.BytesIO(b"GET /api/sessions/s1/wounds/000000.000.jpg HTTP/1.0\r\n\r\n")

        def sendall(self, data: bytes) -> None:
            raise BrokenPipeError(32, "Broken pipe")

    # Handles the request on construction.
    make_handler(sessions)(HungUp(), ("10.0.0.1", 50000), None)  # type: ignore[arg-type]

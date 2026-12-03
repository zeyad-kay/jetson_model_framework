"""The HTTP API (server/api.py), served by a Listener (server/listener.py) over a real SessionManager:
the routes, starting and stopping sessions, and the uploads as the client sees them.

The audio "decoder" is `cat` and the video remux copies the chunk, saying it lasts 1 s; a chunk
that is b"bad" can't be read. The real ones are tested in test_converters.py.

Stopping a session replies once both recordings are finished and marked complete, so a test
checks them right after the reply.
"""

import http.client
import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Optional

import pytest

from common.io import done_marker
from conftest import wait_until
from server.api import Api
from server.listener import Listener, Router
from server.services import WorkerServiceManager
from server.sessions import Session, SessionManager
from server.converters import AudioDecoder, VideoRemuxer

# What the server fixture gives a test: the sessions, and connect() to open a connection to the API.
Server = tuple[SessionManager, Callable[[], http.client.HTTPConnection]]


def fake_remux(chunk: Path, offset: float, out: Path) -> Optional[float]:
    data = chunk.read_bytes()
    if data == b"bad":
        return None
    out.write_bytes(data)
    return 1.0


@pytest.fixture
def server(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    """(sessions, connect): the API served on a free port; connect() opens a connection.

    The upload limits are max_audio_bytes=100 and max_video_bytes=200, unless a test changes
    them with @pytest.mark.parametrize("server", [{...}], indirect=True)."""
    limits = {"max_audio_bytes": 100, "max_video_bytes": 200, **getattr(request, "param", {})}
    monkeypatch.setattr(AudioDecoder, "decoder_cmd", staticmethod(lambda rate: ["cat"]))
    monkeypatch.setattr(VideoRemuxer, "remux", staticmethod(fake_remux))
    sessions = SessionManager(tmp_path, 16000, [])
    services = WorkerServiceManager([], status_timeout=15, monitor_interval=20, monitor=False)
    listener = Listener("127.0.0.1", 0, Api(sessions, services, **limits).routes)
    listener.start()
    connections: list[http.client.HTTPConnection] = []

    def connect() -> http.client.HTTPConnection:
        connection = http.client.HTTPConnection("127.0.0.1", listener.port, timeout=5)
        connections.append(connection)
        return connection

    yield sessions, connect
    for connection in connections:
        connection.close()
    listener.close()
    sessions.close()


def request(connection: http.client.HTTPConnection, method: str, path: str, body: Any = None,
            headers: Optional[dict[str, str]] = None) -> tuple[int, Any]:
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def get(sessions: SessionManager, session_id: str) -> Session:
    """The session session_id, which the test knows exists."""
    session = sessions.get(session_id)
    assert session is not None
    return session


def start(connect: Callable[[], http.client.HTTPConnection]) -> dict:
    status, body = request(connect(), "POST", "/sessions")
    assert status == 201, body
    return body


# --- the routes ---------------------------------------------------------------------------------

def test_each_url_goes_to_its_route_with_the_names_from_the_path() -> None:
    router = Router(Api(None, None, 100, 100).routes)  # type: ignore[arg-type]  # only its routes
    for method, path, pattern, params in [
        ("POST", "/sessions", "/sessions", {}),
        ("POST", "/sessions/3f9a12c4/stop", "/sessions/{session_id}/stop", {"session_id": "3f9a12c4"}),
        ("GET", "/sessions/3f9a12c4/audio", "/sessions/{session_id}/audio", {"session_id": "3f9a12c4"}),
        ("PUT", "/sessions/3f9a12c4/audio", "/sessions/{session_id}/audio", {"session_id": "3f9a12c4"}),
        ("GET", "/sessions/3f9a12c4/video", "/sessions/{session_id}/video", {"session_id": "3f9a12c4"}),
        ("PUT", "/sessions/3f9a12c4/video/7", "/sessions/{session_id}/video/{chunk}",
         {"session_id": "3f9a12c4", "chunk": "7"}),
    ]:
        match = router.match(method, path)
        assert match is not None
        route, found = match
        assert (route.method, route.pattern, found) == (method, pattern, params)
    assert router.match("GET", "/sessions/3f9a12c4/video/7") is None
    assert router.match("PUT", "/sessions/3f9a12c4/audio/extra") is None


def test_a_request_no_route_takes(server: Server) -> None:
    _, connect = server
    status, body = request(connect(), "GET", "/elsewhere")
    assert (status, body) == (404, {"error": "not found"})  # nothing about the routes there are
    status, body = request(connect(), "GET", "/sessions")
    assert status == 405 and "POST" in body["error"]
    assert request(connect(), "GET", "/sessions/s1/video/3")[0] == 405
    assert request(connect(), "GET", "/sessions/s1/audio/3")[0] == 404


# --- sessions -----------------------------------------------------------------------------------

def test_starting_a_session_says_where_to_upload(server: Server) -> None:
    sessions, connect = server
    body = start(connect)
    session_id = body["session_id"]
    assert sessions.get(session_id) is not None
    port = connect().port
    assert body == {"session_id": session_id, "services": {}, "max_audio_bytes": 100, "max_video_bytes": 200,
                    "audio_upload_url": f"http://127.0.0.1:{port}/sessions/{session_id}/audio",
                    "video_upload_url": f"http://127.0.0.1:{port}/sessions/{session_id}/video"}
    # The URLs are built from the address the client reached the server at.
    status, body = request(connect(), "POST", "/sessions", headers={"Host": "192.168.4.1:8000"})
    assert body["audio_upload_url"] == f"http://192.168.4.1:8000/sessions/{body['session_id']}/audio"


def test_stopping_a_session_ends_it_with_what_was_uploaded(server: Server) -> None:
    sessions, connect = server
    session_id = start(connect)["session_id"]
    session = get(sessions, session_id)
    c = connect()
    request(c, "PUT", f"/sessions/{session_id}/audio?offset=0", b"abcd")
    request(c, "PUT", f"/sessions/{session_id}/video/0", b"zero")
    status, body = request(c, "POST", f"/sessions/{session_id}/stop")
    assert (status, body) == (200, {"session_id": session_id, "audio_received": 4, "video_received": 1})
    assert done_marker(session.audio_pcm).exists() and done_marker(session.video_ts).exists()
    assert session.audio_pcm.read_bytes() == b"abcd" and session.video_ts.read_bytes() == b"zero"
    status, body = request(c, "POST", f"/sessions/{session_id}/stop")
    assert status == 409 and "isn't active" in body["error"]


def test_starting_a_session_ends_the_one_active(server: Server) -> None:
    sessions, connect = server
    first = start(connect)["session_id"]
    second = start(connect)["session_id"]
    ended = get(sessions, first)
    assert done_marker(ended.audio_pcm).exists() and done_marker(ended.video_ts).exists()
    status, body = request(connect(), "POST", f"/sessions/{first}/stop")
    assert status == 409 and body["error"] == f"session {first} isn't active; {second} is"


def test_stopping_an_unknown_session_is_refused(server: Server) -> None:
    _, connect = server
    status, reply = request(connect(), "POST", "/sessions/nosuchid/stop")
    assert status == 404 and reply["error"] == "no such session"


# --- uploads ------------------------------------------------------------------------------------

def test_audio_uploads_over_one_connection_and_their_replies(server: Server) -> None:
    sessions, connect = server
    session_id = start(connect)["session_id"]
    url, c = f"/sessions/{session_id}/audio", connect()
    assert request(c, "GET", url) == (200, {"received": 0})
    assert request(c, "PUT", f"{url}?offset=0", b"abcd") == (200, {"received": 4})
    for offset in (0, 2, 9):  # a retry (its reply lost), an overlap, a gap
        status, body = request(c, "PUT", f"{url}?offset={offset}", b"abcd")
        assert status == 409 and body["received"] == 4, offset
    assert request(c, "PUT", f"{url}?offset=4", b"ef") == (200, {"received": 6})
    assert request(c, "GET", url) == (200, {"received": 6})
    assert get(sessions, session_id).audio_aac.read_bytes() == b"abcdef"


def test_video_chunks_over_one_connection_and_their_replies(server: Server) -> None:
    sessions, connect = server
    session_id = start(connect)["session_id"]
    url, c = f"/sessions/{session_id}/video", connect()
    assert request(c, "GET", url) == (200, {"received": 0})
    assert request(c, "PUT", f"{url}/0", b"zero") == (200, {"received": 1})
    for number in (0, 5):  # a retry, a gap
        status, body = request(connect(), "PUT", f"{url}/{number}", b"zero")
        assert status == 409 and body["received"] == 1, number
    assert request(c, "PUT", f"{url}/1", b"bad") == (200, {"received": 2})  # stored; skipped when remuxed
    assert request(c, "PUT", f"{url}/2", b"two") == (200, {"received": 3})
    assert request(c, "GET", url) == (200, {"received": 3})
    session = get(sessions, session_id)
    assert request(c, "POST", f"/sessions/{session_id}/stop")[0] == 200
    assert session.video_ts.read_bytes() == b"zerotwo"
    assert (session.video_dir / "rejected" / "000001.mp4").read_bytes() == b"bad"
    assert not list(session.audio_dir.glob(".incoming-*")) and not list(session.video_dir.glob(".incoming-*"))


def test_bad_uploads_are_refused(server: Server) -> None:
    sessions, connect = server
    session_id = start(connect)["session_id"]
    audio, video = f"/sessions/{session_id}/audio", f"/sessions/{session_id}/video"
    for path in (audio, f"{audio}?offset=-1", f"{audio}?offset=x"):
        status, body = request(connect(), "PUT", path, b"ab")
        assert status == 400 and "offset" in body["error"], path
    for path in (f"{video}/x", f"{video}/-1"):
        status, body = request(connect(), "PUT", path, b"zz")
        assert status == 400 and "chunk number" in body["error"], path
    assert request(connect(), "PUT", f"{audio}?offset=0", b"z" * 101) == (
        413, {"error": "the body holds at most 100 bytes", "max_bytes": 100})
    assert request(connect(), "PUT", f"{video}/0", b"z" * 201) == (
        413, {"error": "the body holds at most 200 bytes", "max_bytes": 200})
    assert request(connect(), "PUT", f"{video}/0", b"z" * 101)[0] == 200  # video has its own limit
    status, body = request(connect(), "PUT", video, b"zz")  # no chunk number: GET's URL
    assert status == 405 and "GET" in body["error"]
    status, body = request(connect(), "PUT", "/sessions/nope/audio?offset=0", b"ab")
    assert status == 404 and body["error"] == "no such session"
    assert request(connect(), "PUT", f"{audio}?offset=0", b"ab", {"Content-Length": "x"})[0] == 400
    assert get(sessions, session_id).audio.received() == 0


@pytest.mark.parametrize("server", [{"max_audio_bytes": 3 * 1024 * 1024 // 2}], indirect=True)
def test_a_large_upload_refused_before_its_body_is_read_still_gets_its_reply(server: Server) -> None:
    """A refusal sent before the body is read (409: not the next piece; 413: too large) must
    reach the client, which reads it only once it has sent all of its body. The server reads
    and drops the rest of the body before it closes the connection: closed with the body
    unread, the connection would be reset, and the reply could be lost with it."""
    sessions, connect = server
    session_id = start(connect)["session_id"]
    url = f"/sessions/{session_id}/audio"
    assert request(connect(), "PUT", f"{url}?offset=0", b"ab") == (200, {"received": 2})
    for _ in range(5):
        status, body = request(connect(), "PUT", f"{url}?offset=0", b"\xff" * (1024 * 1024))  # a retry
        assert (status, body.get("received")) == (409, 2)
        status, body = request(connect(), "PUT", f"{url}?offset=2", b"\xff" * (2 * 1024 * 1024))
        assert (status, body.get("max_bytes")) == (413, 3 * 1024 * 1024 // 2)
    assert get(sessions, session_id).audio.received() == 2  # none of it stored


def test_an_upload_to_a_finished_session_is_gone(server: Server) -> None:
    sessions, connect = server
    session_id = start(connect)["session_id"]
    c = connect()
    request(c, "PUT", f"/sessions/{session_id}/audio?offset=0", b"ab")
    request(c, "POST", f"/sessions/{session_id}/stop")
    status, body = request(c, "PUT", f"/sessions/{session_id}/audio?offset=2", b"cd")
    assert status == 410 and body["received"] == 2
    status, body = request(connect(), "PUT", f"/sessions/{session_id}/video/0", b"zero")
    assert status == 410 and body["received"] == 0


# --- Expect: 100-continue -----------------------------------------------------------------------

def open_socket(connect: Callable[[], http.client.HTTPConnection]) -> socket.socket:
    c = connect()
    return socket.create_connection((c.host, c.port), timeout=5)


def send_headers(sock: socket.socket, path: str, length: int) -> None:
    """A PUT's headers, waiting for "100 Continue" before its body."""
    sock.sendall(f"PUT {path} HTTP/1.1\r\nHost: test\r\nContent-Length: {length}\r\n"
                 "Expect: 100-continue\r\n\r\n".encode())


def read_head(sock: socket.socket) -> bytes:
    """A response's status line and headers, read a byte at a time (nothing past them)."""
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        byte = sock.recv(1)
        assert byte, f"the connection ended after {head!r}"
        head += byte
    return head


def read_reply(sock: socket.socket) -> tuple[bytes, Any]:
    """A final response: (its head, its JSON body)."""
    head = read_head(sock)
    length = int(next(line.split(b":")[1] for line in head.split(b"\r\n")
                      if line.lower().startswith(b"content-length:")))
    body = b""
    while len(body) < length:
        body += sock.recv(length - len(body))
    return head, json.loads(body)


def test_an_upload_that_waits_for_100_continue_is_sent_it_then_stored(server: Server) -> None:
    sessions, connect = server
    session_id = start(connect)["session_id"]
    with open_socket(connect) as sock:
        send_headers(sock, f"/sessions/{session_id}/audio?offset=0", 4)
        assert read_head(sock).startswith(b"HTTP/1.1 100 ")
        sock.sendall(b"abcd")
        head, body = read_reply(sock)
        assert head.startswith(b"HTTP/1.1 200 ") and body == {"received": 4}
        # The connection stays open for the next request.
        send_headers(sock, f"/sessions/{session_id}/video/0", 4)
        assert read_head(sock).startswith(b"HTTP/1.1 100 ")
        sock.sendall(b"zero")
        head, body = read_reply(sock)
        assert head.startswith(b"HTTP/1.1 200 ") and body == {"received": 1}
    assert get(sessions, session_id).audio_aac.read_bytes() == b"abcd"


def test_an_upload_that_waits_for_100_continue_is_refused_without_its_body(server: Server) -> None:
    """A refused upload gets only its reply, no "100 Continue", so its body is never sent; the
    server then closes the connection."""
    sessions, connect = server
    session_id = start(connect)["session_id"]
    audio, video = f"/sessions/{session_id}/audio", f"/sessions/{session_id}/video"
    assert request(connect(), "PUT", f"{audio}?offset=0", b"ab") == (200, {"received": 2})
    for path, length, status, extra in [
        (f"{audio}?offset=0", 2, 409, {"received": 2}),  # a retry
        (f"{audio}?offset=2", 101, 413, {"max_bytes": 100}),  # too large
        (f"{video}/3", 4, 409, {"received": 0}),  # a gap
        ("/sessions/nope/audio?offset=0", 2, 404, {}),
    ]:
        with open_socket(connect) as sock:
            send_headers(sock, path, length)
            head, body = read_reply(sock)
            assert head.startswith(f"HTTP/1.1 {status} ".encode()), (path, head)
            assert b"\r\nConnection: close\r\n" in head
            assert {key: body[key] for key in extra} == extra, path
            assert sock.recv(1) == b""  # closed: the server waits for no body
    assert get(sessions, session_id).audio.received() == 2


def test_a_client_that_sends_its_body_without_waiting_for_100_continue(server: Server) -> None:
    """Expect: 100-continue with the body sent at once (as a client that gave up waiting does):
    stored when it is the next piece, refused (and its body dropped) when it isn't."""
    sessions, connect = server
    session_id = start(connect)["session_id"]
    url, expect = f"/sessions/{session_id}/audio", {"Expect": "100-continue"}
    assert request(connect(), "PUT", f"{url}?offset=0", b"abcd", expect) == (200, {"received": 4})
    status, body = request(connect(), "PUT", f"{url}?offset=0", b"abcd", expect)
    assert status == 409 and body["received"] == 4
    assert get(sessions, session_id).audio_aac.read_bytes() == b"abcd"


def test_after_a_crash_the_client_carries_on_with_its_session_from_what_the_server_holds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AudioDecoder, "decoder_cmd", staticmethod(lambda rate: ["cat"]))
    monkeypatch.setattr(VideoRemuxer, "remux", staticmethod(fake_remux))
    services = WorkerServiceManager([], status_timeout=15, monitor_interval=20, monitor=False)

    def serve() -> tuple[SessionManager, Listener]:
        sessions = SessionManager(tmp_path, 16000, [], resume_window=60)
        sessions.open()
        listener = Listener("127.0.0.1", 0, Api(sessions, services, 100, 200).routes)
        listener.start()
        return sessions, listener

    def connect(listener: Listener) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", listener.port, timeout=5)

    sessions, listener = serve()
    session_id = request(connect(listener), "POST", "/sessions")[1]["session_id"]
    assert request(connect(listener), "PUT", f"/sessions/{session_id}/audio?offset=0", b"abc")[0] == 200
    assert request(connect(listener), "PUT", f"/sessions/{session_id}/video/0", b"c0")[0] == 200
    session = get(sessions, session_id)
    assert wait_until(lambda: session.audio_pcm.exists() and session.audio_pcm.read_bytes() == b"abc")
    assert wait_until(lambda: session.video_ts.exists() and session.video_ts.read_bytes() == b"c0")
    # The server dies: no stop, nothing marked; its decoder goes with it.
    listener.close()
    proc = session.audio_decoder._proc
    assert proc is not None
    proc.kill()
    proc.wait()

    sessions, listener = serve()  # started again
    try:
        assert request(connect(listener), "GET", f"/sessions/{session_id}/audio") == (200, {"received": 3})
        assert request(connect(listener), "GET", f"/sessions/{session_id}/video") == (200, {"received": 1})
        status, body = request(connect(listener), "PUT", f"/sessions/{session_id}/audio?offset=0", b"abc")
        assert status == 409 and body["received"] == 3  # a retry of what it holds
        assert request(connect(listener), "PUT", f"/sessions/{session_id}/audio?offset=3", b"def")[0] == 200
        assert request(connect(listener), "PUT", f"/sessions/{session_id}/video/1", b"c1")[0] == 200
        status, body = request(connect(listener), "POST", f"/sessions/{session_id}/stop")
        assert status == 200 and (body["audio_received"], body["video_received"]) == (6, 2)
        session = get(sessions, session_id)
        assert json.loads(done_marker(session.audio_pcm).read_text()) == {"status": "ok"}
        assert json.loads(done_marker(session.video_ts).read_text()) == {"status": "ok"}
        assert session.audio_pcm.read_bytes() == b"abcdef" and session.video_ts.read_bytes() == b"c0c1"
    finally:
        listener.close()
        sessions.close()

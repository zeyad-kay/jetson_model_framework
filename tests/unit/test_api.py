"""The HTTP API (server/api.py), served by a Listener (server/listener.py) over a real SessionManager:
the routes, starting and stopping sessions, and the uploads as the client sees them.

The audio "decoder" is `cat` and the video remux copies the chunk, saying it lasts 1 s; a chunk
that is b"bad" can't be read. The real ones are tested in test_uploads.py.
"""

import http.client
import json

import pytest

from common.io import done_marker
from server import sessions as server_sessions
from server.api import Api
from server.listener import Listener, Router
from server.services import WorkerServiceManager
from server.sessions import SessionManager


def fake_remux(chunk, offset, out):
    data = chunk.read_bytes()
    if data == b"bad":
        return None
    out.write_bytes(data)
    return 1.0


@pytest.fixture
def server(tmp_path, monkeypatch):
    """(sessions, connect): the API served on a free port; connect() opens a connection."""
    monkeypatch.setattr(server_sessions, "decoder_cmd", lambda rate: ["cat"])
    monkeypatch.setattr(server_sessions, "remux", fake_remux)
    sessions = SessionManager(tmp_path, 16000, [])
    services = WorkerServiceManager([], status_timeout=15, monitor_interval=20, monitor=False)
    listener = Listener("127.0.0.1", 0, Api(sessions, services, max_audio_bytes=100, max_video_bytes=200).routes)
    listener.start()
    connections = []

    def connect() -> http.client.HTTPConnection:
        connection = http.client.HTTPConnection("127.0.0.1", listener.port, timeout=5)
        connections.append(connection)
        return connection

    yield sessions, connect
    for connection in connections:
        connection.close()
    listener.close()
    sessions.close()


def request(connection, method, path, body=None, headers=None):
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def start(connect) -> dict:
    status, body = request(connect(), "POST", "/sessions")
    assert status == 201, body
    return body


# --- the routes ---------------------------------------------------------------------------------

def test_each_url_goes_to_its_route_with_the_names_from_the_path():
    router = Router(Api(None, None, 100, 100).routes)
    for method, path, pattern, params in [
        ("POST", "/sessions", "/sessions", {}),
        ("POST", "/sessions/3f9a12c4/stop", "/sessions/{session_id}/stop", {"session_id": "3f9a12c4"}),
        ("GET", "/sessions/3f9a12c4/audio", "/sessions/{session_id}/audio", {"session_id": "3f9a12c4"}),
        ("PUT", "/sessions/3f9a12c4/audio", "/sessions/{session_id}/audio", {"session_id": "3f9a12c4"}),
        ("GET", "/sessions/3f9a12c4/video", "/sessions/{session_id}/video", {"session_id": "3f9a12c4"}),
        ("PUT", "/sessions/3f9a12c4/video/7", "/sessions/{session_id}/video/{chunk}",
         {"session_id": "3f9a12c4", "chunk": "7"}),
    ]:
        route, found = router.match(method, path)
        assert (route.method, route.pattern, found) == (method, pattern, params)
    assert router.match("GET", "/sessions/3f9a12c4/video/7") is None
    assert router.match("PUT", "/sessions/3f9a12c4/audio/extra") is None


def test_a_request_no_route_takes(server):
    _, connect = server
    status, body = request(connect(), "GET", "/elsewhere")
    assert status == 404 and "POST /sessions" in body["routes"] and "PUT /sessions/{session_id}/video/{chunk}" in body["routes"]
    status, body = request(connect(), "GET", "/sessions")
    assert status == 405 and "POST" in body["error"]
    assert request(connect(), "GET", "/sessions/s1/video/3")[0] == 405
    assert request(connect(), "GET", "/sessions/s1/audio/3")[0] == 404


# --- sessions -----------------------------------------------------------------------------------

def test_starting_a_session_says_where_to_upload(server):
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


def test_stopping_a_session_ends_it_with_what_was_uploaded(server):
    sessions, connect = server
    session_id = start(connect)["session_id"]
    session = sessions.get(session_id)
    c = connect()
    request(c, "PUT", f"/sessions/{session_id}/audio?offset=0", b"abcd")
    request(c, "PUT", f"/sessions/{session_id}/video/0", b"zero")
    status, body = request(c, "POST", f"/sessions/{session_id}/stop")
    assert (status, body) == (200, {"session_id": session_id, "audio_received": 4, "video_received": 1})
    assert session.join(5)
    assert done_marker(session.audio_pcm).exists() and done_marker(session.video_ts).exists()
    assert session.audio_pcm.read_bytes() == b"abcd" and session.video_ts.read_bytes() == b"zero"
    status, body = request(c, "POST", f"/sessions/{session_id}/stop")
    assert status == 409 and "isn't active" in body["error"]


def test_starting_a_session_ends_the_one_active(server):
    sessions, connect = server
    first = start(connect)["session_id"]
    second = start(connect)["session_id"]
    assert sessions.get(first).join(5)
    status, body = request(connect(), "POST", f"/sessions/{first}/stop")
    assert status == 409 and body["error"] == f"session {first} isn't active; {second} is"


def test_stopping_an_unknown_session_is_refused(server):
    _, connect = server
    status, reply = request(connect(), "POST", "/sessions/nosuchid/stop")
    assert status == 404 and reply["error"] == "no such session"


# --- uploads ------------------------------------------------------------------------------------

def test_audio_uploads_over_one_connection_and_their_replies(server):
    sessions, connect = server
    session_id = start(connect)["session_id"]
    url, c = f"/sessions/{session_id}/audio", connect()
    assert request(c, "GET", url) == (200, {"received": 0})
    assert request(c, "PUT", f"{url}?offset=0", b"abcd") == (200, {"received": 4})
    assert request(c, "PUT", f"{url}?offset=0", b"abcd") == (200, {"received": 4})  # a retry
    status, body = request(c, "PUT", f"{url}?offset=9", b"xy")
    assert status == 409 and body["received"] == 4
    assert request(c, "PUT", f"{url}?offset=4", b"ef") == (200, {"received": 6})
    assert request(c, "GET", url) == (200, {"received": 6})
    assert sessions.get(session_id).audio_aac.read_bytes() == b"abcdef"


def test_video_chunks_over_one_connection_and_their_replies(server):
    sessions, connect = server
    session_id = start(connect)["session_id"]
    url, c = f"/sessions/{session_id}/video", connect()
    assert request(c, "GET", url) == (200, {"received": 0})
    assert request(c, "PUT", f"{url}/0", b"zero") == (200, {"received": 1})
    assert request(connect(), "PUT", f"{url}/0", b"zero") == (200, {"received": 1})  # a retry
    status, body = request(connect(), "PUT", f"{url}/5", b"five")
    assert status == 409 and body["received"] == 1
    status, body = request(c, "PUT", f"{url}/1", b"bad")
    assert status == 422 and body["received"] == 2  # skipped: go on with chunk 2
    assert request(c, "PUT", f"{url}/2", b"two") == (200, {"received": 3})
    assert request(c, "GET", url) == (200, {"received": 3})
    assert sessions.get(session_id).video_ts.read_bytes() == b"zerotwo"


def test_bad_uploads_are_refused(server):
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
    assert sessions.get(session_id).audio.received == 0


def test_an_upload_to_a_finished_session_is_gone(server):
    sessions, connect = server
    session_id = start(connect)["session_id"]
    c = connect()
    request(c, "PUT", f"/sessions/{session_id}/audio?offset=0", b"ab")
    request(c, "POST", f"/sessions/{session_id}/stop")
    assert sessions.get(session_id).join(5)
    status, body = request(c, "PUT", f"/sessions/{session_id}/audio?offset=2", b"cd")
    assert status == 410 and body["received"] == 2
    status, body = request(connect(), "PUT", f"/sessions/{session_id}/video/0", b"zero")
    assert status == 410 and body["received"] == 0

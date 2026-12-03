"""The dashboard (dashboard/app.py, store.py), through Flask's test client: what the device pushes
(/ingest/...) and what the page reads back (/api/...), offline sessions, resumable recording
uploads, and requests that are refused."""

import gzip
import io
import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("flask")  # in the tests image; not on a host without it

from flask.testing import FlaskClient  # noqa: E402

from dashboard.app import create_app  # noqa: E402
from dashboard.store import Store  # noqa: E402

VITALS = [{"segment": 0, "extractions": [
    {"entity": "heart_rate", "value": 88, "unit": "bpm", "quotes": [{"text": "HR 88", "time": 3.5}]}]}]


def snapshot(state: str = "recording", **extra: object) -> dict:
    """A snapshot as the sync agent sends it (sync_agent/sessions.py, Sessions.detail)."""
    return {"id": "s1", "started": 1000.0, "updated": 1010.0, "state": state,
            "live": state in ("recording", "processing"), "waiting": [], "problems": [], "has_epcr": True,
            "extractions": {"vital_signs": VITALS, "progress": {"segment": 0, "end": 5.0}},
            "wounds": [], "download": None, **extra}


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path, offline_after=30)


@pytest.fixture
def client(store: Store) -> FlaskClient:
    return create_app(store).test_client()


def push(client: FlaskClient, etag: str = '"e1"', **kwargs: object) -> None:
    body = gzip.compress(json.dumps({"etag": etag, "snapshot": snapshot(**kwargs)}).encode())  # type: ignore[arg-type]
    reply = client.put("/ingest/sessions/s1", data=body,
                       headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
    assert reply.status_code == 204, reply.data


def test_the_page_and_its_files_are_served(client: FlaskClient) -> None:
    assert b"<html" in client.get("/").data.lower()
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/../app.py").status_code == 404


def test_a_pushed_snapshot_is_listed_and_its_detail_has_the_epcr(client: FlaskClient) -> None:
    assert client.get("/api/sessions").get_json() == []
    client.post("/ingest/heartbeat")
    push(client)
    [summary] = client.get("/api/sessions").get_json()
    assert summary["id"] == "s1" and summary["state"] == "recording" and summary["has_epcr"]
    reply = client.get("/api/sessions/s1")
    detail = reply.get_json()
    assert detail["epcr"]["vital_signs"][0]["value"] == "88 bpm" and "extractions" not in detail
    assert client.get("/api/sessions/s1", headers={"If-None-Match": reply.headers["ETag"]}).status_code == 304
    push(client, etag='"e2"', state="processing")
    reply = client.get("/api/sessions/s1", headers={"If-None-Match": reply.headers["ETag"]})
    assert reply.status_code == 200 and reply.get_json()["state"] == "processing"


def test_the_heartbeat_answers_with_what_is_held(client: FlaskClient) -> None:
    assert client.post("/ingest/heartbeat").get_json() == {"sessions": {}}
    push(client)
    assert client.post("/ingest/heartbeat").get_json() == {"sessions": {"s1": '"e1"'}}


def test_a_live_session_is_offline_once_the_device_goes_quiet(client: FlaskClient, store: Store) -> None:
    push(client)
    assert client.get("/api/sessions/s1").get_json()["state"] == "recording"
    store.last_seen -= 31  # type: ignore[operator]  # set by the push
    detail = client.get("/api/sessions/s1").get_json()
    assert detail["state"] == "offline" and detail["live"]
    client.post("/ingest/heartbeat")
    assert client.get("/api/sessions/s1").get_json()["state"] == "recording"


def test_a_finished_session_is_never_offline(client: FlaskClient, store: Store) -> None:
    push(client, state="done")
    store.last_seen = None
    assert client.get("/api/sessions/s1").get_json()["state"] == "done"


def test_wounds_are_listed_once_held_with_their_device_time(client: FlaskClient) -> None:
    wound = {"name": "000012.340.jpg", "time": 1005.0, "seconds": 12.34, "url": "x", "boxes": "y"}
    push(client, wounds=[wound])
    assert client.get("/api/sessions/s1").get_json()["wounds"] == []  # named, but not uploaded yet
    assert client.put("/ingest/sessions/s1/wounds/000012.340.jpg?time=1005123", data=b"jpeg").status_code == 204
    [w] = client.get("/api/sessions/s1").get_json()["wounds"]
    assert w["url"] == "/api/sessions/s1/wounds/000012.340.jpg?v=1005123" and w["boxes"] is None
    client.put("/ingest/sessions/s1/wounds/000012.340.box?time=1005200", data=b"1 2 3 4\n")
    [w] = client.get("/api/sessions/s1").get_json()["wounds"]
    assert client.get(w["url"]).data == b"jpeg" and client.get(w["boxes"]).data == b"1 2 3 4\n"
    held = client.get("/ingest/sessions/s1").get_json()
    assert held["wounds"] == {"000012.340.jpg": 1005123, "000012.340.box": 1005200} and held["etag"] == '"e1"'


def test_a_recording_is_uploaded_in_order_and_downloadable_once_whole(client: FlaskClient) -> None:
    push(client, state="processing")
    url = "/ingest/sessions/s1/exports/video.mp4"
    reply = client.put(f"{url}?offset=0&size=10", data=b"01234")
    assert reply.status_code == 200 and reply.get_json() == {"received": 5, "size": 10, "complete": False}
    reply = client.put(f"{url}?offset=2&size=10", data=b"23456")  # not the next byte: none taken
    assert reply.status_code == 409 and reply.get_json()["received"] == 5
    assert client.get("/api/sessions/s1").get_json()["download"] is None
    assert client.get("/ingest/sessions/s1").get_json()["exports"]["video.mp4"]["received"] == 5
    reply = client.put(f"{url}?offset=5&size=10", data=b"56789")
    assert reply.get_json() == {"received": 10, "size": 10, "complete": True}
    download = client.get("/api/sessions/s1").get_json()["download"]
    assert download == {"url": "/api/sessions/s1/download", "files": ["video.mp4"]}
    reply = client.get(download["url"])
    assert reply.headers["Content-Disposition"] == 'attachment; filename="session-s1.zip"'
    with zipfile.ZipFile(io.BytesIO(reply.data)) as zf:
        assert zf.read("video.mp4") == b"0123456789"


def test_a_recording_of_another_size_starts_over(client: FlaskClient) -> None:
    url = "/ingest/sessions/s1/exports/audio.mp3"
    client.put(f"{url}?offset=0&size=10", data=b"01234")
    assert client.put(f"{url}?offset=5&size=12", data=b"x").status_code == 409  # from 0, then
    assert client.put(f"{url}?offset=0&size=3", data=b"abc").get_json()["complete"]


@pytest.mark.parametrize("method, path, body", [
    ("put", "/ingest/sessions/..", b"{}"),
    ("put", "/ingest/sessions/s1", b"not json"),
    ("put", "/ingest/sessions/s1", b'{"etag": "e"}'),
    ("put", "/ingest/sessions/s1/wounds/notes.txt?time=1", b""),
    ("put", "/ingest/sessions/s1/wounds/a.jpg", b""),
    ("put", "/ingest/sessions/s1/exports/other.mp4?offset=0&size=1", b"x"),
    ("put", "/ingest/sessions/s1/exports/audio.mp3?offset=0&size=1", b"xy"),
    ("put", "/ingest/sessions/s1/exports/audio.mp3?offset=2&size=1", b""),
])
def test_what_the_device_sends_wrong_is_refused(client: FlaskClient, method: str, path: str, body: bytes) -> None:
    reply = getattr(client, method)(path, data=body)
    assert reply.status_code in (400, 404) and "error" in reply.get_json()


@pytest.mark.parametrize("path", [
    "/api/sessions/nope",
    "/api/sessions/s1/wounds/missing.jpg",
    "/api/sessions/s1/wounds/..%2Fsnapshot.json",
    "/api/sessions/s1/download",
])
def test_what_isnt_held_is_not_found(client: FlaskClient, path: str) -> None:
    push(client)
    reply = client.get(path)
    assert reply.status_code == 404 and "error" in reply.get_json()

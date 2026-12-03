"""The sync agent (sync_agent/agent.py) pushing to a real dashboard (dashboard/app.py) over HTTP:
snapshots only when a session changes, wound images before the snapshot that names them,
recordings in pieces going on from where an upload stopped, and a dashboard that is down or lost
its data."""

import io
import json
import shutil
import threading
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("flask")  # the dashboard's; in the tests image, not on a host without it

from werkzeug.serving import make_server  # noqa: E402

from conftest import make_session  # noqa: E402
from dashboard.app import create_app  # noqa: E402
from dashboard.store import Store  # noqa: E402
from sync_agent.agent import Agent, Exports  # noqa: E402
from sync_agent.cloud import Cloud, CloudError  # noqa: E402
from sync_agent.sessions import Sessions  # noqa: E402
from sync_helpers import RECORDINGS, SERVICES, mark  # noqa: E402


class Dashboard:
    """The dashboard on a port of its own, keeping what it is sent in data_dir."""

    def __init__(self, data_dir: Path):
        self.store = Store(data_dir, offline_after=30)
        self.httpd = make_server("127.0.0.1", 0, create_app(self.store), threaded=True)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def get(self, path: str) -> bytes:
        with urllib.request.urlopen(self.url + path, timeout=5) as r:
            return r.read()

    def json(self, path: str) -> object:
        return json.loads(self.get(path))

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def sessions_dir(tmp_path: Path) -> Path:
    (tmp_path / "sessions").mkdir()
    return tmp_path / "sessions"


@pytest.fixture
def dashboard(tmp_path: Path) -> Iterator[Dashboard]:
    d = Dashboard(tmp_path / "dashboard")
    yield d
    d.stop()


def agent_for(sessions_dir: Path, url: str) -> Agent:
    return Agent(Sessions(sessions_dir, live_window=60), Cloud(url, 5), max_age=0, heartbeat_interval=0)


def test_a_session_is_pushed_when_it_changes_and_not_otherwise(sessions_dir: Path, dashboard: Dashboard) -> None:
    s = make_session(sessions_dir, "s1", services=SERVICES)
    agent = agent_for(sessions_dir, dashboard.url)
    assert agent.sync_once() == 1
    assert dashboard.json("/api/sessions/s1")["epcr"] is None  # type: ignore[index]
    assert agent.sync_once() == 0  # nothing changed
    (s / "extractions" / "vital_signs.json").write_text(json.dumps([{"segment": 0, "extractions": [
        {"entity": "heart_rate", "value": 88, "unit": "bpm", "quotes": [{"text": "HR 88", "time": 3.5}]}]}]))
    (s / "extractions" / "progress.json").write_text(json.dumps({"segment": 0, "end": 5.0}))
    assert agent.sync_once() == 1
    detail = dashboard.json("/api/sessions/s1")
    assert detail["epcr"]["vital_signs"][0]["value"] == "88 bpm" and detail["state"] == "recording"  # type: ignore[index]


def test_wound_images_are_uploaded_once_and_again_when_they_change(sessions_dir: Path, dashboard: Dashboard) -> None:
    s = make_session(sessions_dir, "s1", services=SERVICES)
    wounds = s / "video" / "wounds"
    wounds.mkdir()
    (wounds / "000001.000.jpg").write_bytes(b"first")
    (wounds / "000001.000.box").write_text("1 2 3 4\n")
    agent = agent_for(sessions_dir, dashboard.url)
    agent.sync_once()
    [w] = dashboard.json("/api/sessions/s1")["wounds"]  # type: ignore[index]
    assert dashboard.get(w["url"]) == b"first" and dashboard.get(w["boxes"]) == b"1 2 3 4\n"
    (wounds / "000001.000.box").write_text("5 6 7 8\n")
    agent.sync_once()
    [w] = dashboard.json("/api/sessions/s1")["wounds"]  # type: ignore[index]
    assert dashboard.get(w["boxes"]) == b"5 6 7 8\n"


def test_recordings_are_uploaded_in_pieces_once_recording_stops(sessions_dir: Path, dashboard: Dashboard) -> None:
    s = make_session(sessions_dir, "s1", services=SERVICES)
    sessions = Sessions(sessions_dir, live_window=60)
    agent, exports = agent_for(sessions_dir, dashboard.url), Exports(sessions, Cloud(dashboard.url, 5), 0, chunk_size=1000)
    (s / "video" / "video.mp4").write_bytes(bytes(range(256)) * 20)  # 5120 bytes: 6 pieces
    agent.sync_once()
    assert exports.sync_once() == 0  # not until the recordings are marked complete
    for rel in RECORDINGS:
        mark(s, rel)
    assert exports.sync_once() == 1 and exports.sync_once() == 0
    agent.sync_once()
    detail = dashboard.json("/api/sessions/s1")
    assert detail["download"]["files"] == ["video.mp4"]  # type: ignore[index]
    with zipfile.ZipFile(io.BytesIO(dashboard.get(detail["download"]["url"]))) as zf:  # type: ignore[index]
        assert zf.read("video.mp4") == bytes(range(256)) * 20


def test_an_upload_cut_off_goes_on_from_where_it_stopped(sessions_dir: Path, dashboard: Dashboard) -> None:
    s = make_session(sessions_dir, "s1", services=SERVICES)
    for rel in RECORDINGS:
        mark(s, rel)
    data = bytes(range(256)) * 20
    (s / "audio" / "audio.mp3").write_bytes(data)
    Cloud(dashboard.url, 5).put_export("s1", "audio.mp3", 0, len(data), data[:3000])  # then the link dropped

    sent: list[int] = []

    class Counting(Cloud):
        def put_export(self, session_id: str, name: str, offset: int, size: int, data: bytes) -> dict:
            sent.append(offset)
            return super().put_export(session_id, name, offset, size, data)

    exports = Exports(Sessions(sessions_dir, live_window=60), Counting(dashboard.url, 5), 0, chunk_size=1000)
    assert exports.sync_once() == 1
    assert sent == [3000, 4000, 5000]
    assert dashboard.store.export_status("s1", "audio.mp3")["complete"]
    assert (dashboard.store.data_dir / "s1" / "exports" / "audio.mp3").read_bytes() == data


def test_a_dashboard_that_is_down_is_caught_up_with_once_it_is_back(
        sessions_dir: Path, tmp_path: Path) -> None:
    import socket

    with socket.socket() as sock:  # a port nothing listens on, yet
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    make_session(sessions_dir, "s1", services=SERVICES)
    agent = agent_for(sessions_dir, f"http://127.0.0.1:{port}")
    with pytest.raises(CloudError):
        agent.sync_once()
    d = Dashboard(tmp_path / "dashboard")
    try:
        agent.cloud.url = d.url
        assert agent.sync_once() == 1
        assert [x["id"] for x in d.json("/api/sessions")] == ["s1"]  # type: ignore[union-attr]
    finally:
        d.stop()


def test_a_dashboard_that_lost_its_data_is_sent_it_again(sessions_dir: Path, dashboard: Dashboard) -> None:
    s = make_session(sessions_dir, "s1", services=SERVICES)
    (s / "video" / "wounds").mkdir()
    (s / "video" / "wounds" / "000001.000.jpg").write_bytes(b"jpeg")
    agent = agent_for(sessions_dir, dashboard.url)
    agent.sync_once()
    shutil.rmtree(dashboard.store.data_dir / "s1")
    assert agent.sync_once() == 1  # the heartbeat said it holds nothing of s1
    [w] = dashboard.json("/api/sessions/s1")["wounds"]  # type: ignore[index]
    assert dashboard.get(w["url"]) == b"jpeg"


def test_sessions_older_than_max_age_are_not_pushed(sessions_dir: Path, dashboard: Dashboard) -> None:
    make_session(sessions_dir, "old", services=SERVICES, age=7200)
    make_session(sessions_dir, "new", services=SERVICES)
    agent = Agent(Sessions(sessions_dir, live_window=60), Cloud(dashboard.url, 5), max_age=3600, heartbeat_interval=0)
    assert agent.sync_once() == 1
    assert [x["id"] for x in dashboard.json("/api/sessions")] == ["new"]  # type: ignore[union-attr]

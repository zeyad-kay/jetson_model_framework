"""WorkerServiceClient and WorkerServiceManager (server/services.py): reading the model services'
heartbeats, and which of them are up."""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import pytest

from server.services import WorkerServiceClient, WorkerServiceManager


def beat(path: Path, state: str = "idle", age: float = 0.0, session: Optional[str] = None) -> None:
    path.write_text(json.dumps({"service": path.stem, "pid": 1, "state": state, "session": session,
                                "updated": time.time() - age}))


@pytest.mark.parametrize("state, age, up", [
    ("idle", 0, True),
    ("working", 5, True),
    ("loading", 0, False),  # can't work on a session yet
    ("stopped", 0, False),
    ("idle", 30, False),  # stale: the service died without saying so
])
def test_a_service_is_up_while_its_heartbeat_is_fresh_and_it_can_work(
        tmp_path: Path, state: str, age: float, up: bool) -> None:
    path = tmp_path / "asr_service.json"
    beat(path, state, age)
    client = WorkerServiceClient(path, status_timeout=15)
    assert client.name == "asr_service"
    assert client.check() is up and client.up is up


def test_a_service_without_a_readable_heartbeat_is_down(tmp_path: Path) -> None:
    path = tmp_path / "asr_service.json"
    client = WorkerServiceClient(path, status_timeout=15)
    assert client.check() is False and client.status() is None
    path.write_text("{half")
    assert client.check() is False


def test_up_and_down_are_logged_once_per_change(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="server.services")
    path = tmp_path / "video_service.json"
    client = WorkerServiceClient(path, status_timeout=15)
    beat(path)
    client.check()
    client.check()
    beat(path, "stopped")
    client.check()
    assert caplog.text.count("video_service is up") == 1
    assert caplog.text.count("video_service is down (stopped)") == 1


def test_the_manager_reports_every_service(tmp_path: Path) -> None:
    paths = [tmp_path / f"{name}.json" for name in ("asr_service", "llm_extraction_service", "video_service")]
    beat(paths[0])
    beat(paths[2], "working", session="s1")
    manager = WorkerServiceManager(paths, status_timeout=15, monitor_interval=60, monitor=False)
    assert manager.names == ["asr_service", "llm_extraction_service", "video_service"]
    assert manager.status() == {"asr_service": None, "llm_extraction_service": None, "video_service": None}
    expected = {"asr_service": True, "llm_extraction_service": False, "video_service": True}
    assert manager.start() == expected
    assert manager.status() == expected
    manager.stop()

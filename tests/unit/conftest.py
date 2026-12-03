"""Unit tests: the services' logic without models or GPUs, one directory per service (common/
for what they share), one file per part of it. Run from the repo root (see the README's "Unit
tests"): in the tests image, or on any machine with pytest, numpy and Pillow, where the tests
that need a full ffmpeg skip:

    python3 -m pytest tests/unit

The directories have no __init__.py, so pytest imports each test file by its own name: names
must be unique across the directories (test_asr_reader.py, test_llm_extraction_reader.py, ...),
and a directory's shared helpers go in a module named for it (asr_fakes.py, upload_helpers.py).
"""

import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import pytest

if TYPE_CHECKING:
    from common.service import WorkerService

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # common/, llm_extraction_service/, ...


def make_session(sessions_dir: Union[str, Path], name: str, services: Optional[Iterable[str]] = None,
                 age: Optional[float] = None,
                 subdirs: Iterable[str] = ("audio", "transcript", "video", "extractions")) -> Path:
    """A session directory as the server creates it: its subdirectories, then session.json naming `services`
    (None: no list, every service). age: seconds since it was created (session.json's mtime)."""
    import json
    import os

    path = Path(sessions_dir) / name
    for sub in subdirs:
        (path / sub).mkdir(parents=True, exist_ok=True)
    path.mkdir(parents=True, exist_ok=True)
    info: dict[str, object] = {"id": name, "created": "2026-11-20T00:00:00+00:00"}
    if services is not None:
        info["services"] = list(services)
    (path / "session.json").write_text(json.dumps(info))
    if age is not None:
        then = time.time() - age
        os.utime(path / "session.json", (then, then))
    return path


# The settings every process (the model services, the server, the dashboard) reads from the shared
# .env (common/config.py).
SHARED_SETTINGS = ("SESSIONS_DIR", "LOGS_DIR", "STATUS_DIR", "LOG_LEVEL", "SESSION_MAX_AGE",
                   "SESSION_ABANDON_TIMEOUT")


@pytest.fixture
def no_shared_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clears the shared settings from the environment, so Config.load() reads only the file given."""
    for name in SHARED_SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def env_file(tmp_path: Path, no_shared_env: None) -> Path:
    """A shared .env, for each service's Config.load() to read."""
    path = tmp_path / ".env"
    path.write_text("SESSIONS_DIR=/data/sessions\nLOGS_DIR=/data/logs\nSTATUS_DIR=/data/status\n"
                    "SESSION_MAX_AGE=60\nSESSION_ABANDON_TIMEOUT=120\n")
    return path


def wait_until(condition: Callable[[], object], timeout: float = 5.0, interval: float = 0.01) -> bool:
    """Polls condition() until it is true; False if timeout seconds pass first."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(interval)
    return bool(condition())


class Runner:
    """Runs a service's run() on a background thread, and shuts it down at the end of a test."""

    def __init__(self, service: "WorkerService") -> None:
        self.service = service
        self.thread = threading.Thread(target=service.run, daemon=True)

    def start(self) -> "Runner":
        self.thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self.service.shutdown()
        self.thread.join(timeout)
        assert not self.thread.is_alive(), "run() did not return after shutdown()"


# The run_service fixture: run_service(service) starts it, and returns its Runner.
RunService = Callable[["WorkerService"], Runner]


@pytest.fixture
def run_service() -> Iterator[RunService]:
    """run_service(service) starts service.run() on a thread; it is shut down after the test."""
    runners: list[Runner] = []

    def start(service: "WorkerService") -> Runner:
        runner = Runner(service).start()
        runners.append(runner)
        return runner

    yield start
    for runner in runners:
        if runner.thread.is_alive():
            runner.stop()

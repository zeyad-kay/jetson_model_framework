"""WorkerService (common/service.py): what the base class does, not what a service does.

The fake service implements only what WorkerService leaves to a service (load_model,
output_path, resume, open_reader, setup, save, finalize_outputs) and records each call; it
overrides nothing WorkerService implements, so poll, predict, cleanup and the loop are the real
ones. Its reader has no logic either: it plays a script the test gives it (an input, nothing
new, the end of the input, or an action), so a test says exactly what the service sees and
checks only how WorkerService reacts.

- One session (_run_session, on the test's thread): the steps in order, failures, giving up,
  shutdown.
- Which session it takes (_next_session).
- The loop (run(), on a thread): sessions one after another, each tried once, shutdown while
  idle, the heartbeat.
"""

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, Union

import pytest

from conftest import RunService, make_session, wait_until
from common.model import StreamingModel
from common.service import WorkerService

log = logging.getLogger("unit.worker_service")

# A step of a reader's script: an input's value, None (nothing new yet), an exception to raise
# (EOFError: the input has finished), or an action to run, whose result (a value, or None) is
# what the reader returns.
Step = Union[int, None, type[BaseException], BaseException, Callable[[], Optional[int]]]

END = EOFError  # the script step for "the input has finished"


class Calls:
    """The calls the fake service, its model and its reader receive, in order; raises in the
    one named fail_in."""

    def __init__(self, fail_in: Optional[str] = None) -> None:
        self.log: list[tuple[str, Any]] = []
        self.fail_in = fail_in

    def __call__(self, name: str, arg: Any = None) -> None:
        self.log.append((name, arg))
        if name == self.fail_in:
            raise RuntimeError(f"{name} failed")

    def args(self, name: str) -> list[Any]:
        return [arg for n, arg in self.log if n == name]


class FakeModel(StreamingModel):
    """Multiplies each input's value by 10."""

    def __init__(self, calls: Calls) -> None:
        self.calls = calls

    def start(self) -> None:
        self.calls("start")

    def predict(self, inputs: dict) -> int:
        self.calls("predict", inputs["value"])
        return inputs["value"] * 10

    def stop(self) -> None:
        self.calls("stop")


class ScriptedReader:
    """Plays its script, a step per read(); once it is played, there is nothing new."""

    def __init__(self, script: list[Step], calls: Calls) -> None:
        self.script = list(script)
        self.calls = calls

    def read(self) -> Optional[dict]:
        if not self.script:
            return None
        step = self.script.pop(0)
        if isinstance(step, type) and issubclass(step, BaseException):
            raise step("end of script")
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            step = step()
        return None if step is None else {"value": step}

    def close(self) -> None:
        self.calls("close")


class FakeService(WorkerService):
    """Each session's reader plays scripts[<session id>] (by default: the input has finished).
    Its output is <session>/fake, so its marker is <session>/fake.done."""

    def __init__(self, sessions_dir: Path, scripts: Optional[dict[str, list[Step]]] = None,
                 fail_in: Optional[str] = None, **kwargs: Any) -> None:
        kwargs.setdefault("scan_interval", 0.01)
        kwargs.setdefault("abandon_timeout", 2.0)  # a script missing its END fails, not hangs
        super().__init__("fake", sessions_dir, 0.01, log, **kwargs)
        self.scripts = scripts if scripts is not None else {}
        self.calls = Calls(fail_in)
        self.reader: Optional[ScriptedReader] = None

    def load_model(self) -> FakeModel:
        self.calls("load_model")
        return FakeModel(self.calls)

    def output_path(self, session_dir: Path) -> Path:
        return session_dir / "fake"

    def resume(self, session_dir: Path) -> None:
        self.calls("resume", session_dir.name)

    def open_reader(self, session_dir: Path) -> ScriptedReader:
        self.calls("open_reader", session_dir.name)
        self.reader = ScriptedReader(self.scripts.get(session_dir.name, [END]), self.calls)
        return self.reader

    def setup(self, session_dir: Path) -> None:
        self.calls("setup", session_dir.name)
        self._model.start()

    def save(self, inputs: dict, outputs: Any) -> None:
        self.calls("save", (inputs["value"], outputs))

    def finalize_outputs(self) -> None:
        self.calls("finalize_outputs")


def run_session(service: FakeService, session_id: str) -> None:
    """What run() does for one session, on the test's thread: loads the model (once), then
    works on the session until it ends."""
    if service._model is None:
        service._model = service.load_model()
    service._run_session(session_id)


def marker(session: Path) -> Any:
    path = session / "fake.done"
    return json.loads(path.read_text()) if path.exists() else None


@pytest.fixture(autouse=True)
def logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=log.name)


# ── one session ──────────────────────────────────────────────────────────────


def test_runs_each_step_in_order_and_marks_the_output_ok(tmp_path: Path) -> None:
    s1 = make_session(tmp_path, "s1")
    service = FakeService(tmp_path, {"s1": [1, None, None, 2, END]})
    run_session(service, "s1")
    assert service.calls.log == [
        ("load_model", None),
        ("resume", "s1"),            # before the reader: it may carry on from an earlier run
        ("open_reader", "s1"),
        ("setup", "s1"),
        ("start", None),
        ("predict", 1), ("save", (1, 10)),  # predict() is the model's, and save gets its outputs
        ("predict", 2), ("save", (2, 20)),  # nothing new (None) is waited out, not the end
        ("close", None),             # the reader is closed before cleanup
        ("stop", None),              # cleanup: the model, then the outputs, then the marker
        ("finalize_outputs", None),
    ]
    assert marker(s1) == {"status": "ok"}


@pytest.mark.parametrize("step", ["resume", "open_reader", "setup", "start", "predict", "save"])
def test_a_failing_step_ends_the_session_and_marks_the_output_failed(tmp_path: Path, step: str,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    s1 = make_session(tmp_path, "s1")
    service = FakeService(tmp_path, {"s1": [1, 2, END]}, fail_in=step)
    run_session(service, "s1")
    assert "session s1 failed" in caplog.text
    assert service.calls.args("predict") in ([], [1])  # nothing after the step that failed
    assert ("predict", 2) not in service.calls.log
    cleanup = [("stop", None), ("finalize_outputs", None)]  # still runs, after a failure
    if step in ("resume", "open_reader"):  # no reader yet: nothing to close
        assert service.calls.log[-2:] == cleanup and ("close", None) not in service.calls.log
    else:  # the reader is closed before cleanup
        assert service.calls.log[-3:] == [("close", None)] + cleanup
    assert marker(s1) == {"status": "failed"}


def test_a_reader_that_fails_to_close_leaves_the_output_ok(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    s1 = make_session(tmp_path, "s1")
    service = FakeService(tmp_path, {"s1": [1, END]}, fail_in="close")
    run_session(service, "s1")
    assert "session s1 failed to close its reader" in caplog.text
    assert service.calls.log[-2:] == [("stop", None), ("finalize_outputs", None)]
    assert marker(s1) == {"status": "ok"}  # the input had finished, and every input was saved


def test_outputs_that_fail_to_finalize_are_left_unmarked(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    s1 = make_session(tmp_path, "s1")
    service = FakeService(tmp_path, {"s1": [1, END]}, fail_in="finalize_outputs")
    run_session(service, "s1")
    assert "session s1 failed to clean up" in caplog.text
    assert marker(s1) is None


def test_a_session_whose_input_never_finishes_is_given_up_on(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    s1 = make_session(tmp_path, "s1")
    last_input = 0.0

    def one() -> int:
        nonlocal last_input
        last_input = time.monotonic()
        return 1

    service = FakeService(tmp_path, {"s1": [one]}, abandon_timeout=0.2)  # then nothing, ever: no END
    run_session(service, "s1")
    assert time.monotonic() - last_input >= 0.2
    assert "giving up on session s1" in caplog.text
    assert service.calls.args("predict") == [1]
    assert service.calls.log[-3:] == [("close", None), ("stop", None), ("finalize_outputs", None)]
    assert marker(s1) == {"status": "abandoned"}


def test_new_inputs_or_changes_in_the_session_keep_it_going(tmp_path: Path) -> None:
    s1 = make_session(tmp_path, "s1")
    recording = s1 / "audio" / "audio.pcm"

    def later(value: int) -> Callable[[], int]:
        return lambda: (time.sleep(0.1), value)[1]

    def grows() -> None:  # no input, but the session's recording still grows (a long silence)
        time.sleep(0.1)
        with recording.open("ab") as f:
            f.write(b"\0" * 100)

    # 0.5 s of inputs, then 0.5 s of changes without inputs: each longer than the timeout.
    script: list[Step] = []
    script.extend(later(v) for v in range(5))
    script.extend([grows] * 5)
    service = FakeService(tmp_path, {"s1": script}, abandon_timeout=0.3)
    run_session(service, "s1")
    assert service.reader is not None and service.reader.script == []  # not given up on before its end
    assert service.calls.args("predict") == list(range(5))
    assert marker(s1) == {"status": "abandoned"}  # given up on once both stopped


def test_shutdown_ends_the_session_once_nothing_is_new_and_leaves_it_unmarked(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    s1 = make_session(tmp_path, "s1")
    service = FakeService(tmp_path)
    # 2 was recorded before the shutdown: still processed. Then nothing new: the session ends.
    service.scripts["s1"] = [1, lambda: service.shutdown(), 2, None, 3]
    run_session(service, "s1")
    assert service.calls.args("predict") == [1, 2]
    assert service.calls.log[-2:] == [("stop", None), ("finalize_outputs", None)]
    assert marker(s1) is None  # so the next run of the service resumes it
    assert "session s1 interrupted by shutdown" in caplog.text


def test_shutdown_once_the_input_has_finished_still_marks_the_output(tmp_path: Path) -> None:
    s1 = make_session(tmp_path, "s1")
    service = FakeService(tmp_path)
    service.scripts["s1"] = [1, lambda: service.shutdown(), END]
    run_session(service, "s1")
    assert marker(s1) == {"status": "ok"}  # the session was complete, not interrupted


# ── which session it takes ───────────────────────────────────────────────────


def test_takes_the_newest_session(tmp_path: Path) -> None:
    make_session(tmp_path, "older", age=100)  # never finished, but a newer one exists
    make_session(tmp_path, "newest", age=10)
    (tmp_path / "no_session_json" / "audio").mkdir(parents=True)
    (tmp_path / "stray_file").write_text("")
    assert FakeService(tmp_path, max_session_age=3600)._next_session() == "newest"


@pytest.mark.parametrize("services, taken", [(None, True), (["fake", "other"], True), (["other"], False)])
def test_takes_a_session_only_if_it_is_for_the_service(tmp_path: Path, services: Optional[list[str]],
                                                       taken: bool) -> None:
    make_session(tmp_path, "older", age=100)  # pending: never fallen back to
    make_session(tmp_path, "newest", age=10, services=services)
    assert FakeService(tmp_path)._next_session() == ("newest" if taken else None)


def test_takes_no_session_once_its_output_is_marked(tmp_path: Path) -> None:
    make_session(tmp_path, "older", age=100)  # pending: never fallen back to
    newest = make_session(tmp_path, "newest", age=10)
    (newest / "fake.done").write_text('{"status": "ok"}')
    assert FakeService(tmp_path)._next_session() is None


def test_takes_no_session_older_than_max_session_age(tmp_path: Path) -> None:
    make_session(tmp_path, "newest", age=7200)
    assert FakeService(tmp_path, max_session_age=3600)._next_session() is None
    assert FakeService(tmp_path, max_session_age=8000)._next_session() == "newest"


def test_a_half_written_session_json_is_taken_once_it_is_whole(tmp_path: Path) -> None:
    newest = make_session(tmp_path, "newest")
    (newest / "session.json").write_text('{"id": "new')
    service = FakeService(tmp_path)
    assert service._next_session() is None
    (newest / "session.json").write_text('{"id": "newest", "services": ["fake"]}')
    assert service._next_session() == "newest"


def test_takes_none_without_sessions(tmp_path: Path) -> None:
    assert FakeService(tmp_path)._next_session() is None
    assert FakeService(tmp_path / "missing")._next_session() is None


# ── the loop ─────────────────────────────────────────────────────────────────


def test_works_each_new_session_in_turn_with_the_model_loaded_once(tmp_path: Path, run_service: RunService) -> None:
    service = FakeService(tmp_path)
    # s2 is created while s1 is still going: s1 is finished first.
    service.scripts["s1"] = [1, lambda: (make_session(tmp_path, "s2"), None)[1], 2, END]
    service.scripts["s2"] = [3, END]
    run_service(service)
    s1 = make_session(tmp_path, "s1", age=1)
    assert wait_until(lambda: marker(tmp_path / "s2") is not None)
    assert service.calls.args("resume") == ["s1", "s2"]
    assert service.calls.args("predict") == [1, 2, 3]
    assert service.calls.args("load_model") == [None]
    assert marker(s1) == marker(tmp_path / "s2") == {"status": "ok"}


def test_a_session_is_tried_once_per_run_even_if_it_is_left_unmarked(tmp_path: Path, run_service: RunService,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    service = FakeService(tmp_path, fail_in="finalize_outputs")  # so s1 stays unmarked, and newest
    run_service(service)
    s1 = make_session(tmp_path, "s1")
    assert wait_until(lambda: "session s1 finished" in caplog.text)
    time.sleep(0.2)  # 20 scans
    assert service.calls.args("resume") == ["s1"]
    assert marker(s1) is None


def test_shutdown_while_idle_returns_promptly(tmp_path: Path, run_service: RunService) -> None:
    service = FakeService(tmp_path, scan_interval=30.0)
    runner = run_service(service)
    assert wait_until(lambda: service.calls.args("load_model") == [None])
    started = time.monotonic()
    runner.stop()
    assert time.monotonic() - started < 5


def test_the_heartbeat_says_what_the_service_is_doing(tmp_path: Path, run_service: RunService) -> None:
    status_path = tmp_path / "run" / "fake.json"
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    loaded, working = threading.Event(), threading.Event()
    service = FakeService(sessions, status_path=status_path, heartbeat_interval=0.05)
    load_model = service.load_model
    service.load_model = lambda: (loaded.wait(5), load_model())[1]  # type: ignore[method-assign]
    service.scripts["s1"] = [lambda: (working.wait(5), None)[1], END]

    def status() -> Any:
        try:
            return json.loads(status_path.read_text())
        except (OSError, ValueError):
            return None

    runner = run_service(service)
    assert wait_until(lambda: (status() or {}).get("state") == "loading")
    first = status()["updated"]
    assert wait_until(lambda: status()["updated"] > first)  # refreshed while loading
    assert status()["service"] == "fake" and status()["pid"] > 0
    loaded.set()
    assert wait_until(lambda: status()["state"] == "idle" and status()["session"] is None)
    make_session(sessions, "s1")
    assert wait_until(lambda: status()["state"] == "working" and status()["session"] == "s1")
    working.set()
    assert wait_until(lambda: status()["state"] == "idle")
    runner.stop()
    assert status()["state"] == "stopped"

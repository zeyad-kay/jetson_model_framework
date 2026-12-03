"""Shared helpers for the per-service integration clients (asr/main.py, video/main.py,
extraction/main.py).

An integration client tests one model service on its own, without the server:
it creates a session directory the way the server does, with a session.json naming only
the service under test (which finds the session on disk; the other services leave it
alone), writes the service's input into the session as it would arrive live (PCM
appended in bursts for the ASR, and ffmpeg for video, as the server writes them; segment by
segment for the extraction service, as the ASR would), marks the input complete (<input>.done, as the
server and the ASR do; "failed" if it could not be written), then waits for the service
to mark its output complete (<output>.done, common/service.py's cleanup), checks that it says
{"status": "ok"}, and checks its output.

With --restart-after, it also tests resumption: once the service has started on the session,
it waits that many seconds, kills the service's container as a crash would (SIGKILL,
docker_api.py) while the session is unfinished, and starts it again, the input still being fed
meanwhile. The service must then resume the session (log "resuming after ...") and finish it
"ok", and its output must pass the same checks as without a restart.

Each service has its own directory: main.py (the client), inputs/ (what the client feeds
the service) and ground_truth/ (what the output is compared against).

Output goes to a log file, not the console (testlog.py). Only the standard library is used. The clients need the same view of the
shared volumes as the services (the sessions directory and the logs), and root to write
into the root-owned sessions directory, so on the Jetson they run in the test container
(tests/Dockerfile, see docker-compose.yml).
"""

import argparse
import json
import logging
import secrets
import shlex
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import testlog
from docker_api import DEFAULT_SOCKET, Docker, DockerError
from testlog import fail, log

# The subdirectories every session has (server/sessions.py).
SUBDIRS = ("audio", "transcript", "video", "extractions")


# Writes the service's input into a session directory; returns (ok, description of what it did).
Feed = Callable[[Path], tuple[bool, str]]


def add_common_args(parser: argparse.ArgumentParser, service: str, log_name: str,
                    timeout: float = 300.0, ffmpeg: bool = True) -> None:
    """Options every integration client takes. Defaults are the container paths of .env.example."""
    parser.add_argument("--sessions-dir", type=Path, default=Path("/sessions"),
                        help="the shared sessions directory (default: /sessions)")
    parser.add_argument("--log-file", type=Path, default=Path(f"/logs/{log_name}.log"),
                        help=f"the service's log, named when a session doesn't end ok (default: /logs/{log_name}.log)")
    parser.add_argument("--timeout", type=float, default=timeout,
                        help=f"seconds to wait for the service to mark its output complete once the input is "
                             f"complete (default: {timeout:g})")
    if ffmpeg:
        parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg binary (default: ffmpeg)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would be fed to the service without touching it")
    parser.add_argument("--restart-after", type=float, metavar="SECONDS",
                        help="test resumption: kill the service's container (SIGKILL, as a crash) this many "
                             "seconds after it starts on the session, start it again, and check it resumes "
                             "the session; needs the Docker socket (docker-compose.yml)")
    parser.add_argument("--docker-socket", default=DEFAULT_SOCKET,
                        help=f"the Docker socket, for --restart-after (default: {DEFAULT_SOCKET})")
    testlog.add_args(parser)


def setup_log(service: str, args: argparse.Namespace) -> None:
    """Starts this run's log file, unless it's a --dry-run (which prints instead)."""
    if not args.dry_run:
        testlog.setup(service, args.test_log_dir)


def require_file(path: Path) -> Path:
    """`path`, or exits if it isn't a file."""
    if not path.is_file():
        fail(f"no such file: {path}")
    return path


def create_session(sessions_dir: Path, service: str) -> tuple[str, Path]:
    """Makes a new session directory with the server's layout, for `service` alone; returns (session_id, path).

    Ids are prefixed with "it-" so test sessions are easy to tell apart.
    """
    sessions_dir.mkdir(parents=True, exist_ok=True)
    while True:
        session_id = f"it-{secrets.token_hex(4)}"
        path = sessions_dir / session_id
        try:
            path.mkdir()
        except FileExistsError:
            continue
        for name in SUBDIRS:
            (path / name).mkdir()
        # Last, as the server does: the service may pick the session up from here on.
        write_json_atomic(path / "session.json", {"id": session_id, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                  "services": [service]})
        return session_id, path


def record(cmd: list[str], output: Path) -> int:
    """Runs ffmpeg with its stdout written to `output`, like the server's recorder, and its stderr to the log.

    Ctrl-C stops it early. Returns ffmpeg's exit code (None counts as 0).
    """
    log.info("recording to %s", output)
    log.info("  %s", shlex.join(cmd))
    with open(output, "wb") as out:
        try:
            proc = subprocess.Popen(cmd, stdout=out, stderr=testlog.stream())
        except FileNotFoundError:
            log.error("ffmpeg not found: %s", cmd[0])
            return 1
        try:
            return proc.wait()
        except KeyboardInterrupt:
            log.warning("interrupted, stopping ffmpeg")
            proc.terminate()
            try:
                return proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait()


def ffmpeg_feed(cmd: list[str], input_name: str) -> tuple[Feed, str]:
    """A feed that records ffmpeg's stdout into <session>/input_name, then marks it complete
    (input_name.done), as the server does when it stops recording; and its dry-run description."""
    def feed(session_dir: Path) -> tuple[bool, str]:
        code = record(cmd, session_dir / input_name)
        log.info("ffmpeg finished (exit code %s)", code)
        write_done(session_dir / input_name)
        return code == 0, f"ffmpeg wrote {input_name} (exit code {code})"
    return feed, f"{shlex.join(cmd)} > <session>/{input_name} && touch <session>/{input_name}.done"


def write_json_atomic(path: Path, obj: Any) -> None:
    """Writes obj as JSON via a temp file and a rename, so readers never see a partial write."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_done(path: Path, status: str = "ok") -> None:
    """Marks path complete, as common.io.write_done does: <path>.done holding {"status": status}."""
    write_json_atomic(path.with_name(path.name + ".done"), {"status": status})
    log.info("marked %s complete", path.name)


def session_log(log_file: Path, session_id: str) -> list[str]:
    """The service's log lines from "session <id> started" through "session <id> finished"."""
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    start = next((i for i, line in enumerate(lines) if f"session {session_id} started" in line), None)
    if start is None:
        return []
    end = next((i for i, line in enumerate(lines[start:], start) if f"session {session_id} finished" in line),
               len(lines) - 1)
    return lines[start:end + 1]


def read_json(path: Path) -> Any:
    """The JSON in `path`; None if it isn't there or isn't JSON (yet)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def wait_for_marker(output: Path, timeout: float, log_file: Path) -> Any:
    """Waits for the service to mark `output` complete: the JSON in <output>.done, which it
    writes once it is done with the session, {"status": "ok"}, "failed" or "abandoned"
    (common/service.py, cleanup). None if it didn't within `timeout` seconds."""
    marker = output.with_name(output.name + ".done")
    log.info("waiting up to %gs for %s", timeout, marker)
    deadline = time.monotonic() + timeout
    while True:
        status = read_json(marker)
        if status is not None:
            return status
        if time.monotonic() >= deadline:
            log.error("timed out; see %s", log_file)
            return None
        time.sleep(1.0)


class Checks:
    """Collects pass/fail results and logs them as they come."""

    def __init__(self) -> None:
        self.failed = 0

    def check(self, ok: bool, message: str) -> bool:
        log.log(logging.INFO if ok else logging.ERROR, "  [%s] %s", "PASS" if ok else "FAIL", message)
        if not ok:
            self.failed += 1
        return ok


class Restart:
    """Kills the service mid-session and starts it again (--restart-after), in the background
    while the input is fed. The service's log is overwritten each time it starts (common/log.py),
    so whether it started on the session before the kill is seen here, live."""

    def __init__(self, service: str, args: argparse.Namespace, session_id: str, output: Path):
        self.service, self.args, self.session_id = service, args, session_id
        self.marker = output.with_name(output.name + ".done")
        self.docker = Docker(args.docker_socket)
        try:  # before the session's input is fed: no Docker, no test
            self.container = self.docker.compose_container(service)
        except DockerError as exc:
            fail(f"--restart-after needs {service}'s container, through the Docker socket: {exc}")
        self.result: tuple[bool, str] = (False, f"{service} wasn't restarted")
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def join(self) -> tuple[bool, str]:
        self.thread.join()
        return self.result

    def _run(self) -> None:
        started = f"session {self.session_id} started"
        deadline = time.monotonic() + self.args.timeout
        while started not in read_text(self.args.log_file):
            if time.monotonic() > deadline:
                self.result = (False, f"{self.service} didn't start on the session within {self.args.timeout:g}s, "
                                      f"so it wasn't restarted (see {self.args.log_file})")
                return
            time.sleep(0.5)
        log.info("%s started on the session; killing it in %gs", self.service, self.args.restart_after)
        time.sleep(self.args.restart_after)
        if self.marker.exists():
            self.result = (False, f"{self.service} had finished the session before it was to be killed: "
                                  f"use a smaller --restart-after than {self.args.restart_after:g}")
            return
        log.info("killing %s (container %s), then starting it again", self.service, self.container[:12])
        try:
            self.docker.kill_and_start(self.container)
        except DockerError as exc:
            self.result = (False, f"couldn't restart {self.service}: {exc}")
            return
        log.info("%s is running again", self.service)
        self.result = (True, f"{self.service} was killed {self.args.restart_after:g}s into the session, "
                             "before finishing it, and started again")


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def check_resumed(service: str, log_file: Path, session_id: str, checks: Checks) -> None:
    """The service, started again, resumed the session: its new log has it start on the session
    and carry on from where the killed run got to ("resuming after ...", each service's resume())."""
    lines = session_log(log_file, session_id)
    resumed = next((line for line in lines if "resuming after" in line), None)
    checks.check(resumed is not None,
                 f"{service} resumed the session: {resumed.split(' INFO ')[-1].strip()}" if resumed else
                 f"{service} didn't log that it resumed the session (in {log_file}): it may have had nothing "
                 "to resume yet; try a larger --restart-after")


def run(service: str, args: argparse.Namespace, feed: Feed, dry_run: str,
        verify: Callable[[Path, str, Checks], None], input_name: str, output_name: str) -> None:
    """The whole test: session, feed (which marks <session>/input_name complete), wait for the
    service to mark <session>/output_name complete, verify(session_dir, session_id, checks).
    The output is verified whatever the marker says, to show what the service left; a marker
    other than {"status": "ok"} fails the test all the same.

    Exits 0 if every check passed, 1 otherwise. With --dry-run, prints `dry_run` instead.
    Everything else goes to this run's log file (testlog.setup, unless the caller set it up already).
    """
    if args.dry_run:
        print(dry_run)
        if args.restart_after is not None:
            print(f"meanwhile, {args.restart_after:g}s after {service} starts on the session, kill its container "
                  "(SIGKILL) and start it again")
        return

    if not log.handlers:
        testlog.setup(service, args.test_log_dir)
    session_id, session_dir = create_session(args.sessions_dir, service)
    log.info("session %s at %s", session_id, session_dir)

    restart = Restart(service, args, session_id, session_dir / output_name) if args.restart_after is not None else None
    if restart is not None:
        restart.start()
    fed, fed_message = False, "the input was not written"
    try:
        fed, fed_message = feed(session_dir)
    except KeyboardInterrupt:
        log.warning("interrupted, ending the session")
        fed_message = "interrupted while writing the input"
    finally:
        if not fed:
            # The input may not be marked complete: the service would wait for it forever.
            write_done(session_dir / input_name, "failed")

    checks = Checks()
    log.info("results:")
    checks.check(fed, fed_message)
    status = wait_for_marker(session_dir / output_name, args.timeout, args.log_file)
    marker = f"{output_name}.done"
    if restart is not None:
        restarted = checks.check(*restart.join())
        if restarted and status is not None:
            check_resumed(service, args.log_file, session_id, checks)
    if status is None:
        checks.check(False, f"{service} didn't mark {marker} within {args.timeout:g}s")
    else:
        if not checks.check(status == {"status": "ok"}, f"{service} marked {marker} complete: {status}"):
            log.error("see %s", args.log_file)
        verify(session_dir, session_id, checks)

    if checks.failed:
        fail(f"{service}: {checks.failed} check(s) failed, session {session_id}")
    log.info("%s: all checks passed, session %s", service, session_id)

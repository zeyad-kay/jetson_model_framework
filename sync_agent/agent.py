"""The sync agent: pushes the sessions from the Jetson to the dashboard (dashboard/, in the cloud).
The Jetson is on cellular, behind the carrier's NAT, so nothing can connect to it: it connects
out, and the dashboard keeps what it is sent.

Two loops, each on its own thread, so a long upload over cellular never holds up the live view:

- Snapshots (Agent.sync_once, every interval): for each session (newest first), its snapshot
  (Sessions.detail: state, extractions, wound list, ...) whenever its ETag differs from the one
  the dashboard holds; first the wound images (and .box files) the dashboard doesn't hold yet,
  so the snapshot never names an image it can't show. Every heartbeat_interval, a heartbeat:
  the dashboard shows a live session as offline once it stops hearing from the device, and
  answers with the ETag it holds of each session, so a dashboard that lost its data is sent
  it again.
- Exports (Exports.sync_once): the recordings the server exported (audio.mp3, video.mp4), once
  the session has stopped recording, in chunk_size pieces, going on from what the dashboard
  already holds after a dropout or a restart.

What it pushes is always the latest state, never a change to replay, so a dropout loses nothing:
once the connection is back, the next pass sends whatever changed meanwhile.
"""

import threading
import time
from pathlib import Path

from common.log import get_logger
from sync_agent.cloud import Cloud, CloudError
from sync_agent.sessions import BOX_SUFFIX, Sessions

log = get_logger(__name__)


def time_ms(file: Path) -> int | None:
    """A file's modification time in whole milliseconds (as the wound urls carry it)."""
    try:
        return int(file.stat().st_mtime * 1000)
    except OSError:
        return None


class Agent:
    """Keeps the dashboard's snapshot of each session, and its wound images, up to date."""

    def __init__(self, sessions: Sessions, cloud: Cloud, max_age: float, heartbeat_interval: float):
        self.sessions = sessions
        self.cloud = cloud
        self.max_age = max_age
        self.heartbeat_interval = heartbeat_interval
        self.held: dict[str, str] | None = None  # the snapshot ETag the dashboard holds, by session
        self.wounds: dict[str, dict[str, int]] = {}  # the wound files it holds (name: time_ms), by session
        self.last_heartbeat = float("-inf")

    def sync_once(self) -> int:
        """One pass: a heartbeat if one is due, then every session that changed. Returns how many
        snapshots it pushed. Raises CloudError if the dashboard can't be reached; what was
        pushed before stays pushed."""
        if self.held is None or time.monotonic() - self.last_heartbeat >= self.heartbeat_interval:
            self.held = self.cloud.heartbeat()
            self.last_heartbeat = time.monotonic()
            for session_id in set(self.wounds) - set(self.held):  # it lost them, or never had them
                del self.wounds[session_id]
        pushed = 0
        for path in self.sessions.directories(self.max_age):
            snapshot, etag = self.sessions.detail(path)
            if self.held.get(path.name) != etag:
                self.push(path, snapshot, etag)
                pushed += 1
        return pushed

    def push(self, path: Path, snapshot: dict, etag: str) -> None:
        session_id = path.name
        held = self.wounds.get(session_id)
        if held is None:
            held = dict(self.cloud.holdings(session_id).get("wounds") or {})
        for wound in snapshot["wounds"]:
            names = [wound["name"]] + ([Path(wound["name"]).stem + BOX_SUFFIX] if wound["boxes"] else [])
            for name in names:
                file = self.sessions.wound_file(path, name)
                t = time_ms(file) if file else None
                if t is None or held.get(name) == t:
                    continue
                try:
                    data = file.read_bytes()  # type: ignore[union-attr]  # t is set, so file is
                except OSError:  # removed since it was listed
                    continue
                self.cloud.put_wound(session_id, name, data, t)
                held[name] = t
        self.wounds[session_id] = held
        self.cloud.put_snapshot(session_id, etag, snapshot)
        self.held[session_id] = etag  # type: ignore[index]  # set by sync_once
        log.debug("pushed %s (%s)", session_id, snapshot["state"])


class Exports:
    """Uploads each session's exported recordings, once, picking up where an upload left off."""

    def __init__(self, sessions: Sessions, cloud: Cloud, max_age: float, chunk_size: int):
        self.sessions = sessions
        self.cloud = cloud
        self.max_age = max_age
        self.chunk_size = chunk_size
        self.done: set[tuple[str, str, int]] = set()  # (session, name, size) the dashboard holds whole

    def sync_once(self) -> int:
        """Uploads every export the dashboard doesn't hold whole yet. Returns how many it finished.
        Raises CloudError if the dashboard can't be reached; the bytes it took stay taken."""
        finished = 0
        for path in self.sessions.directories(self.max_age):
            exports = [(f, name, f.stat().st_size) for f, name in self.sessions.exports(path)]
            pending = [e for e in exports if (path.name, e[1], e[2]) not in self.done]
            if not pending:
                continue
            held = self.cloud.holdings(path.name).get("exports") or {}
            for file, name, size in pending:
                self.upload(path.name, file, name, size, held.get(name) or {})
                self.done.add((path.name, name, size))
                finished += 1
        return finished

    def upload(self, session_id: str, file: Path, name: str, size: int, held: dict) -> None:
        offset = held.get("received", 0) if held.get("size") == size else 0
        if held.get("complete") and offset == size:
            return
        log.info("uploading %s/%s from byte %d of %d", session_id, name, offset, size)
        with open(file, "rb") as f:
            while True:
                f.seek(offset)
                data = f.read(self.chunk_size)
                reply = self.cloud.put_export(session_id, name, offset, size, data)
                if reply.get("complete"):
                    log.info("uploaded %s/%s (%d bytes)", session_id, name, size)
                    return
                received = reply.get("received")
                if not isinstance(received, int) or not 0 <= received < size or received == offset:
                    raise CloudError(f"upload of {session_id}/{name} at byte {offset}: unexpected reply {reply}")
                offset = received  # its next byte, or where it holds to if it took none


def run(loops: dict[str, tuple[object, float]], stop: threading.Event) -> list[threading.Thread]:
    """Starts each loop ({name: (an Agent or Exports, seconds between passes)}) on its own thread,
    each pass after the last until stop is set. A pass that fails is logged once, until one
    succeeds again."""
    threads = []
    for name, (loop, interval) in loops.items():
        def forever(loop: object = loop, name: str = name, interval: float = interval) -> None:
            failing = False
            while not stop.is_set():
                try:
                    loop.sync_once()  # type: ignore[attr-defined]
                    if failing:
                        log.info("%s: the dashboard is reachable again", name)
                    failing = False
                except CloudError as e:
                    if not failing:
                        log.warning("%s: %s; retrying every %.0f s", name, e, interval)
                    failing = True
                except Exception:
                    log.exception("%s: pass failed", name)
                stop.wait(interval)
        thread = threading.Thread(target=forever, name=name, daemon=True)
        thread.start()
        threads.append(thread)
    return threads

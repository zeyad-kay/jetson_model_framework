"""A few calls of the Docker Engine API, over its unix socket, with only the standard library:
enough to find a compose service's container, kill it as a crash would and start it again. The
integration tests use it for --restart-after (harness.py), which needs the socket mounted in the
test container (docker-compose.yml)."""

import http.client
import json
import socket
import time
import urllib.parse
from typing import Any, Optional

DEFAULT_SOCKET = "/var/run/docker.sock"


class DockerError(Exception):
    """A Docker API call failed, or the container didn't do what was asked."""


class _UnixConnection(http.client.HTTPConnection):
    """HTTP over a unix socket."""

    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._path)
        self.sock = sock


class Docker:
    def __init__(self, socket_path: str = DEFAULT_SOCKET, timeout: float = 30.0):
        self.socket_path = socket_path
        self.timeout = timeout

    def request(self, method: str, path: str, query: Optional[dict[str, str]] = None,
                ok: tuple[int, ...] = (200, 201, 204)) -> tuple[int, Any]:
        """(status, body: JSON decoded, else bytes); DockerError if the status isn't in `ok`."""
        url = path + ("?" + urllib.parse.urlencode(query) if query else "")
        conn = _UnixConnection(self.socket_path, self.timeout)
        try:
            conn.request(method, url)
            reply = conn.getresponse()
            data = reply.read()
        except OSError as exc:
            raise DockerError(f"{method} {path} over {self.socket_path}: {exc}") from exc
        finally:
            conn.close()
        body: Any = data
        if data and (reply.getheader("Content-Type") or "").startswith("application/json"):
            body = json.loads(data)
        if reply.status not in ok:
            raise DockerError(f"{method} {path}: {reply.status} {body!r}")
        return reply.status, body

    def _own_project(self) -> Optional[str]:
        """The compose project of the container this runs in (its hostname is its id); None if
        it doesn't run in one Docker knows."""
        try:
            _, me = self.request("GET", f"/containers/{socket.gethostname()}/json")
        except DockerError:
            return None
        return ((me.get("Config") or {}).get("Labels") or {}).get("com.docker.compose.project")

    def compose_container(self, service: str) -> str:
        """The id of compose service `service`'s container (not one `docker compose run` made), in
        this one's compose project if this runs in one; DockerError unless there is exactly one."""
        labels = [f"com.docker.compose.service={service}", "com.docker.compose.oneoff=False"]
        project = self._own_project()
        if project:
            labels.append(f"com.docker.compose.project={project}")
        _, found = self.request("GET", "/containers/json", {"all": "1", "filters": json.dumps({"label": labels})})
        if len(found) != 1:
            raise DockerError(f"{len(found)} containers labelled {labels}, not one")
        return found[0]["Id"]

    def state(self, container: str) -> dict[str, Any]:
        _, info = self.request("GET", f"/containers/{container}/json")
        return info["State"]

    def kill_and_start(self, container: str, timeout: float = 60.0) -> None:
        """Kills the container with SIGKILL, as a crash would (no shutdown, no clean-up), then
        starts it again, unless its restart policy already has; returns once it is running again.
        DockerError if it wasn't running, or isn't again within `timeout` seconds."""
        before = self.state(container)["StartedAt"]
        self.request("POST", f"/containers/{container}/kill", {"signal": "SIGKILL"})
        deadline = time.monotonic() + timeout
        while True:
            state = self.state(container)
            if state["Running"] and state["StartedAt"] != before:
                return
            if not state["Running"] and not state.get("Restarting"):
                self.request("POST", f"/containers/{container}/start", ok=(204, 304))
            if time.monotonic() > deadline:
                raise DockerError(f"not running again {timeout:g}s after it was killed: {state}")
            time.sleep(0.5)

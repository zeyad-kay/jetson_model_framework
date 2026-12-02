"""A small HTTP server with routes and JSON replies, on the standard library.

    routes = [Route("GET", "/sessions/{session_id}/audio", "What it does.", handler), ...]
    with Listener(host, port, routes):
        ...

Each request goes to the route whose method and pattern match it: handler(request, **the names
the pattern took from the path) returns (status, dict), sent back as JSON. A handler refuses a
request by raising HttpError. A request no route takes gets 404, or 405 if its path is another
method's. There are helpers for the usual checks: Request.limit() and whole_number().

A client may send a request's headers with "Expect: 100-continue" and wait for "100 Continue"
before sending its body. The server sends it only when the handler starts reading the body, so a
request refused before then (a 409, a 413, ...) is refused without its body ever being sent.

It knows nothing of the server's URLs or what they do; that is api.py.
"""

import io
import json
import re
import socket
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any, Optional, Union
from urllib.parse import parse_qsl, urlsplit

from common.log import get_logger

log = get_logger(__name__)

Reply = tuple[int, dict[str, Any]]

# After a reply sent before the request's body was read (a 409, a 413, ...): how long the rest of
# the body is read and dropped before the connection is closed (see _Handler._drain).
DRAIN_SECONDS = 10.0


class HttpError(Exception):
    """Raised by a handler to reply `status` with {"error": message, **extra}."""

    def __init__(self, status: int, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status = status
        self.extra = extra


class BodyCutOff(Exception):
    """The client went away before sending all of the request's body."""


class Body:
    """A request's body, `length` bytes, read from the connection as it is asked for.

    Raises BodyCutOff if the connection ends first. What the handler doesn't read is read and
    dropped after the reply, and the connection is then closed (see _Handler._drain).
    `before_read`, if given, is called once, before the first read: the listener sends
    "100 Continue" there to a client that waits for it (see _Handler.handle_expect_100).
    """

    def __init__(self, stream: io.BufferedIOBase, length: int,
                 before_read: Optional[Callable[[], None]] = None) -> None:
        self._stream = stream
        self.length = length
        self.remaining = length
        self._before_read = before_read

    def _start(self) -> None:
        """Calls before_read, the first time there is something to read."""
        if self._before_read is not None and self.remaining:
            before_read, self._before_read = self._before_read, None
            before_read()

    def read(self) -> bytes:
        """All of the body (what is left of it)."""
        self._start()
        data = self._stream.read(self.remaining)
        self.remaining -= len(data)
        if self.remaining:
            raise BodyCutOff(f"{self.length - self.remaining} of {self.length} bytes")
        return data

    def save(self, path: Union[str, Path], block_size: int = 1024 * 1024) -> None:
        """Writes the body (what is left of it) to `path`, a block at a time: it may be large."""
        self._start()
        with open(path, "wb") as out:
            while self.remaining:
                data = self._stream.read(min(block_size, self.remaining))
                if not data:
                    raise BodyCutOff(f"{self.length - self.remaining} of {self.length} bytes")
                out.write(data)
                self.remaining -= len(data)


@dataclass
class Request:
    method: str  # "GET", "PUT", "POST"
    path: str  # without the query, e.g. "/sessions/3f9a12c4/audio"
    query: dict[str, str]  # e.g. {"offset": "245760"}
    host: str  # the address and port the client reached the server at, e.g. "192.168.4.1:8000"
    body: Body  # empty for a request without one

    def limit(self, max_bytes: int) -> None:
        """Raises HttpError (413, with max_bytes) if the body is larger than max_bytes."""
        if self.body.length > max_bytes:
            raise HttpError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"the body holds at most {max_bytes} bytes",
                            max_bytes=max_bytes)


def whole_number(text: Optional[str], name: str) -> int:
    """`text` (from the path or the query) as a whole number, at least 0; raises HttpError (400)
    otherwise."""
    try:
        if text is None:
            raise ValueError
        number = int(text)
        if number < 0:
            raise ValueError
    except ValueError:
        raise HttpError(HTTPStatus.BAD_REQUEST, f"{name} must be a whole number, at least 0") from None
    return number


class Route:
    """method + pattern -> handler. Each {name} in the pattern matches one path segment, and is
    passed to handler(request, name=...)."""

    def __init__(self, method: str, pattern: str, description: str, handler: Callable[..., Reply]) -> None:
        self.method = method
        self.pattern = pattern
        self.description = description
        self.handler = handler
        self._regex = re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", pattern) + "$")

    def match(self, path: str) -> Optional[dict[str, str]]:
        """The names the pattern takes from `path`; None if it doesn't match."""
        found = self._regex.match(path)
        return found.groupdict() if found else None


class Router:
    """Dispatches requests to their routes."""

    def __init__(self, routes: list[Route]) -> None:
        self.routes = routes

    def match(self, method: str, path: str) -> Optional[tuple[Route, dict[str, str]]]:
        """(the route for method and path, the names its pattern took from the path); None if
        there is none."""
        for route in self.routes:
            params = route.match(path)
            if params is not None and route.method == method:
                return route, params
        return None

    def handle(self, request: Request) -> Reply:
        """The reply to `request`: its route's, the HttpError its handler raised, or 404 / 405."""
        match = self.match(request.method, request.path)
        if match is None:
            allowed = [route.method for route in self.routes if route.match(request.path) is not None]
            if allowed:
                return HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"{request.method} not allowed; use {', '.join(allowed)}"}
            return HTTPStatus.NOT_FOUND, {"error": "not found"}
        route, params = match
        try:
            return route.handler(request, **params)
        except HttpError as exc:
            return exc.status, {"error": str(exc), **exc.extra}


def url_host(host: str) -> str:
    """Brackets an IPv6 address so it can go in a URL."""
    return f"[{host}]" if ":" in host else host


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"
    protocol_version = "HTTP/1.1"  # keep-alive: a client can send every request on one connection
    timeout = 30  # seconds a client may stall mid-request before its connection is dropped
    server_version = "jetson-server"
    _expect_continue = False  # this request's client waits for "100 Continue" before its body

    def handle_expect_100(self) -> bool:
        """For a request with "Expect: 100-continue": notes that its client waits, and sends
        nothing yet. "100 Continue" goes out when the handler starts reading the body
        (_send_continue); a request refused before then gets only its reply, and its body is
        never sent. (The standard library would send "100 Continue" at once.)"""
        self._expect_continue = True
        return True

    def _send_continue(self) -> None:
        self.send_response_only(HTTPStatus.CONTINUE)
        self.end_headers()

    def do_GET(self) -> None:
        self._handle()

    def do_PUT(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def _handle(self) -> None:
        expect_continue, self._expect_continue = self._expect_continue, False
        header = self.headers.get("Content-Length")
        if header is None and (self.command == "PUT" or "Transfer-Encoding" in self.headers):
            return self._reply(HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length is required"})
        try:
            length = int(header or 0)
            if length < 0:
                raise ValueError
        except ValueError:
            return self._reply(HTTPStatus.BAD_REQUEST, {"error": "bad Content-Length"})
        url = urlsplit(self.path)
        local, port = self.connection.getsockname()[:2]
        host = self.headers.get("Host") or f"{url_host(local)}:{port}"
        body = Body(self.rfile, length, self._send_continue if expect_continue else None)
        request = Request(self.command, url.path, dict(parse_qsl(url.query)), host, body)
        try:
            status, reply = self.server.router.handle(request)
        except BodyCutOff as exc:
            log.info("%s %s was cut off after %s", self.command, url.path, exc)
            self.close_connection = True
            return
        except Exception:
            log.exception("error handling %s %s", self.command, self.path)
            status, reply = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal error"}
        # The body wasn't all read: the connection is closed after the reply, its rest read and
        # dropped first. A client that waits for "100 Continue" and wasn't sent it sends no body
        # (unless it gave up waiting), and hangs up once it has the reply.
        if body.remaining:
            self.close_connection = True
        self._reply(status, reply)
        if body.remaining:
            self._drain(body)

    def _reply(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _drain(self, body: Body) -> None:
        """After a reply sent before the body was read: reads and drops the rest of the body, for
        up to DRAIN_SECONDS, before the connection is closed.

        Closing a connection with data from the client still unread makes the system reset it, and
        a client that is still sending (it reads the reply only once its body is sent) may then
        lose the reply. So our side is shut down first, which ends the reply for the client, and
        the rest of the body is read until it is all in, the client hangs up, or the time is up."""
        deadline = time.monotonic() + DRAIN_SECONDS
        remaining = body.remaining
        try:
            self.connection.shutdown(socket.SHUT_WR)
            while remaining:
                left = deadline - time.monotonic()
                if left <= 0:
                    log.info("client %s: gave up reading the rest of a body (%d bytes)",
                             self.client_address[0], remaining)
                    return
                self.connection.settimeout(left)
                data = self.rfile.read1(min(1024 * 1024, remaining))
                if not data:
                    return  # the client hung up
                remaining -= len(data)
        except OSError:
            pass  # the client hung up or stalled: nothing more to do

    def log_message(self, format: str, *args: Any) -> None:
        log.debug("client %s: %s", self.client_address[0], format % args)


class _Server(ThreadingHTTPServer):
    router: Router  # set by Listener.start
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A client that hangs up or stalls isn't an error of ours: no traceback.
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            log.info("client %s: %s", client_address[0], exc)
        else:
            log.exception("error serving client %s", client_address[0])


class Listener:
    """Serves `routes` over HTTP on host:port, each request on its own thread.

    A PUT must have a Content-Length (411 otherwise). There is no authentication and no
    encryption: only expose the port to a trusted network.
    """

    def __init__(self, host: str, port: int, routes: list[Route]) -> None:
        self.host = host
        self.port = port
        self.router = Router(routes)
        self._server: Optional[_Server] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._server = _Server((self.host, self.port), _Handler)
        self._server.router = self.router
        self.port = self._server.server_address[1]  # resolves port 0
        self._thread = threading.Thread(target=self._server.serve_forever, name="listener", daemon=True)
        self._thread.start()
        log.info("listening on http://%s:%d", self.host, self.port)

    def close(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join()
        self._server = None

    def __enter__(self) -> "Listener":
        self.start()
        return self

    def __exit__(self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException],
                 tb: Optional[TracebackType]) -> None:
        self.close()

"""A small HTTP server with routes and JSON replies, on the standard library.

    routes = [Route("GET", "/sessions/{session_id}/audio", "What it does.", handler), ...]
    with Listener(host, port, routes):
        ...

Each request goes to the route whose method and pattern match it: handler(request, **the names
the pattern took from the path) returns (status, dict), sent back as JSON. A handler refuses a
request by raising HttpError. A request no route takes gets 404 with the routes there are, or 405
if its path is another method's. There are helpers for the usual checks: Request.limit() and
whole_number().

It knows nothing of the server's URLs or what they do; that is api.py.
"""

import json
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, Optional, Union
from urllib.parse import parse_qsl, urlsplit

from common.log import get_logger

log = get_logger(__name__)

Reply = tuple[int, dict]


class HttpError(Exception):
    """Raised by a handler to reply `status` with {"error": message, **extra}."""

    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status = status
        self.extra = extra


class BodyCutOff(Exception):
    """The client went away before sending all of the request's body."""


class Body:
    """A request's body, `length` bytes, read from the connection as it is asked for.

    Raises BodyCutOff if the connection ends first. What the handler doesn't read stays unread;
    the listener then closes the connection after the reply, since it would be taken for the
    next request.
    """

    def __init__(self, stream: BinaryIO, length: int):
        self._stream = stream
        self.length = length
        self.remaining = length

    def read(self) -> bytes:
        """All of the body (what is left of it)."""
        data = self._stream.read(self.remaining)
        self.remaining -= len(data)
        if self.remaining:
            raise BodyCutOff(f"{self.length - self.remaining} of {self.length} bytes")
        return data

    def save(self, path: Union[str, Path], block_size: int = 1024 * 1024) -> None:
        """Writes the body (what is left of it) to `path`, a block at a time: it may be large."""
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
        number = int(text)
        if number < 0:
            raise ValueError
    except (TypeError, ValueError):
        raise HttpError(HTTPStatus.BAD_REQUEST, f"{name} must be a whole number, at least 0") from None
    return number


class Route:
    """method + pattern -> handler. Each {name} in the pattern matches one path segment, and is
    passed to handler(request, name=...)."""

    def __init__(self, method: str, pattern: str, description: str, handler: Callable[..., Reply]):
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

    def __init__(self, routes: list[Route]):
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
            return HTTPStatus.NOT_FOUND, {
                "error": "not found",
                "routes": {f"{route.method} {route.pattern}": route.description for route in self.routes},
            }
        route, params = match
        try:
            return route.handler(request, **params)
        except HttpError as exc:
            return exc.status, {"error": str(exc), **exc.extra}


def url_host(host: str) -> str:
    """Brackets an IPv6 address so it can go in a URL."""
    return f"[{host}]" if ":" in host else host


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: a client can send every request on one connection
    timeout = 30  # seconds a client may stall mid-request before its connection is dropped
    server_version = "jetson-server"

    def do_GET(self) -> None:
        self._handle()

    def do_PUT(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def _handle(self) -> None:
        length = self.headers.get("Content-Length")
        if length is None and (self.command == "PUT" or "Transfer-Encoding" in self.headers):
            return self._reply(HTTPStatus.LENGTH_REQUIRED, {"error": "Content-Length is required"})
        try:
            length = int(length or 0)
            if length < 0:
                raise ValueError
        except ValueError:
            return self._reply(HTTPStatus.BAD_REQUEST, {"error": "bad Content-Length"})
        url = urlsplit(self.path)
        local, port = self.connection.getsockname()[:2]
        host = self.headers.get("Host") or f"{url_host(local)}:{port}"
        body = Body(self.rfile, length)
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
        if body.remaining:
            self.close_connection = True
        self._reply(status, reply)

    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        log.debug("client %s: %s", self.client_address[0], format % args)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:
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

    def __init__(self, host: str, port: int, routes: list[Route]):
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
        self._thread.join()
        self._server = None

    def __enter__(self) -> "Listener":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

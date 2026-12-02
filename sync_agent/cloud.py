"""The sync agent's client for the dashboard's ingest API (dashboard/app.py, /ingest/...), over
plain HTTP(S) with the standard library. Every call either gets the dashboard's answer or raises
CloudError: the agent retries on its next pass."""

import gzip
import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import quote, urlencode


class CloudError(Exception):
    """The dashboard couldn't be reached, or refused the request."""


class Cloud:
    """The dashboard at url (https://dashboard.example), waiting timeout seconds for each reply."""

    def __init__(self, url: str, timeout: float):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def heartbeat(self) -> dict[str, str]:
        """Tells the dashboard the device is up; the snapshot ETag it holds for each session."""
        reply = self._request("POST", "/ingest/heartbeat")
        sessions = reply.get("sessions") if isinstance(reply, dict) else None
        return dict(sessions) if isinstance(sessions, dict) else {}

    def holdings(self, session_id: str) -> dict[str, Any]:
        """What the dashboard holds of the session: {"etag", "wounds": {name: time_ms},
        "exports": {name: {"received", "size", "complete"}}}."""
        return self._request("GET", f"/ingest/sessions/{quote(session_id)}")

    def put_snapshot(self, session_id: str, etag: str, snapshot: dict) -> None:
        body = gzip.compress(json.dumps({"etag": etag, "snapshot": snapshot}, ensure_ascii=False).encode("utf-8"))
        self._request("PUT", f"/ingest/sessions/{quote(session_id)}", body,
                      {"Content-Type": "application/json", "Content-Encoding": "gzip"})

    def put_wound(self, session_id: str, name: str, data: bytes, time_ms: int) -> None:
        self._request("PUT", f"/ingest/sessions/{quote(session_id)}/wounds/{quote(name)}?{urlencode({'time': time_ms})}",
                      data, {"Content-Type": "application/octet-stream"})

    def put_export(self, session_id: str, name: str, offset: int, size: int, data: bytes) -> dict[str, Any]:
        """Sends data as the bytes at offset of the export (size bytes in all): the dashboard's
        {"received", "size", "complete"} after it. If the dashboard holds a different number of
        bytes than offset, it takes none, and "received" says where to go on from."""
        return self._request("PUT", f"/ingest/sessions/{quote(session_id)}/exports/{quote(name)}?"
                             + urlencode({"offset": offset, "size": size}),
                             data, {"Content-Type": "application/octet-stream"}, accept=(409,))

    def _request(self, method: str, path: str, body: bytes | None = None,
                 headers: dict[str, str] | None = None, accept: tuple[int, ...] = ()) -> Any:
        """The JSON of the reply (None if it has none). A status of 400 or more raises CloudError,
        unless it is in accept."""
        request = urllib.request.Request(self.url + path, data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                data = reply.read()
        except urllib.error.HTTPError as e:
            data = e.read()
            if e.code not in accept:
                raise CloudError(f"{method} {path}: {e.code} {data[:200]!r}") from e
        except (urllib.error.URLError, OSError) as e:
            raise CloudError(f"{method} {path}: {getattr(e, 'reason', e)}") from e
        try:
            return json.loads(data) if data else None
        except ValueError as e:
            raise CloudError(f"{method} {path}: not JSON") from e

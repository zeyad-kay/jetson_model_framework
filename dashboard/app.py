"""The dashboard's web server (Flask), in the cloud: the Jetson's sync agent pushes the sessions to
it (/ingest/...), it keeps them (store.py), and serves the page and its JSON to browsers (/api/...).
The Jetson is on cellular, behind the carrier's NAT, so the dashboard never connects to it.

For the page:

    GET /                         the page (static/index.html)
    GET /static/<file>            its scripts and styles
    GET /api/sessions             [{id, started, updated, state, live, waiting, problems, has_epcr}],
                                  newest first (see Store.summary)
    GET /api/sessions/<id>        {id, started, updated, state, live, waiting, problems, epcr, wounds,
                                  download}: epcr is built from the session's extractions
                                  (epcr.py), null until the extraction service has taken in its
                                  first segment; wounds lists the wound images held, earliest in
                                  the video first: [{name, time, seconds, url, boxes}] (time: the
                                  file's modification time on the device; seconds: the frame's
                                  position in the video, from a name like 000012.340.jpg, else
                                  null; boxes: the url of its <stem>.box, else null); download is
                                  {url, files} once a recording is held whole, else null. Carries
                                  an ETag, so a page polling it gets 304 Not Modified until the
                                  session changes.
    GET /api/sessions/<id>/wounds/<name>
                                  one of those images, or a .box file: its bounding boxes, one
                                  "x0 y0 x1 y1" line of image pixels per box
    GET /api/sessions/<id>/download
                                  session-<id>.zip of the recordings held whole (audio.mp3,
                                  video.mp4), streamed; 404 until there is one

For the device (sync_agent/cloud.py), each request counting as a sign of life:

    POST /ingest/heartbeat        {"sessions": {<id>: <etag>}}: the snapshot ETag held of each
    GET  /ingest/sessions/<id>    {"etag", "wounds": {<name>: <time_ms>}, "exports": {<name>:
                                  {"received", "size", "complete"}}}: what is held of it
    PUT  /ingest/sessions/<id>    {"etag", "snapshot"} (JSON, may be gzip-encoded): the
                                  session's latest snapshot (sync_agent/sessions.py,
                                  Sessions.detail); 204
    PUT  /ingest/sessions/<id>/wounds/<name>?time=<ms>
                                  a wound image or .box file, and its time on the device; 204
    PUT  /ingest/sessions/<id>/exports/<name>?offset=<n>&size=<total>
                                  the bytes at offset of a recording of size bytes:
                                  {"received", "size", "complete"} after; 409 with the same if
                                  they aren't the next ones it needs (offset 0 starts over)

Errors are {"error": <why>} with their status. There is no authentication yet.
"""

import gzip
import io
import json
import mimetypes
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import BadRequest, HTTPException, NotFound, RequestEntityTooLarge

from common.log import get_logger
from dashboard.epcr import build
from dashboard.store import BOX_SUFFIX, EXPORT_NAMES, WOUND_SUFFIXES, Store, UploadMismatch, valid_name, zip_chunks

log = get_logger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY = 64 << 20  # bytes in one request: a snapshot, a wound image, an export's piece
mimetypes.add_type("text/plain", BOX_SUFFIX)


def create_app(store: Store) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY
    app.json.ensure_ascii = False  # type: ignore[attr-defined]  # names and quotes as written
    app.json.sort_keys = False  # type: ignore[attr-defined]  # keep each object's fields in order

    def session_dir(session_id: str) -> Path:
        d = store.directory(session_id)
        if d is None:
            raise NotFound("no such session")
        return d

    def ingest_id(session_id: str) -> str:
        if not valid_name(session_id):
            raise BadRequest("not a session id")
        return session_id

    # ── the page ───────────────────────────────────────────────────────────

    @app.get("/")
    @app.get("/index.html")
    def page() -> Response:
        return no_cache(send_from_directory(STATIC_DIR, "index.html"))

    @app.get("/static/<path:name>")
    def static_file(name: str) -> Response:
        return no_cache(send_from_directory(STATIC_DIR, name))

    @app.get("/api/sessions")
    def list_sessions() -> Response:
        return no_cache(jsonify(store.list()))

    @app.get("/api/sessions/<session_id>")
    def session_detail(session_id: str) -> Response:
        summary, extractions, etag = store.detail(session_dir(session_id))
        if request.headers.get("If-None-Match") == etag:
            response = Response(status=304)
        else:
            response = jsonify({**summary, "epcr": build(extractions)})
        response.headers["ETag"] = etag
        return no_cache(response)

    @app.get("/api/sessions/<session_id>/wounds/<name>")
    def wound(session_id: str, name: str) -> Response:
        file = store.wound_file(session_dir(session_id), name)
        if file is None:
            raise NotFound("no such wound file")
        try:
            # Its url carries its time, so the page never needs to revalidate.
            response = send_file(file, mimetype=mimetypes.guess_type(file.name)[0], conditional=False, etag=False)
        except OSError:  # replaced since it was listed
            raise NotFound("no such wound file")
        return no_cache(response)

    @app.get("/api/sessions/<session_id>/download")
    def download(session_id: str) -> Response:
        d = session_dir(session_id)
        files = store.exports(d)
        if not files:
            raise NotFound("no recordings to download yet")
        response = Response(zip_chunks(files), mimetype="application/zip")
        response.headers["Content-Disposition"] = f'attachment; filename="session-{d.name}.zip"'
        response.headers["Cache-Control"] = "no-store"
        return response

    # ── the device ─────────────────────────────────────────────────────────

    @app.before_request
    def heard_from_device() -> None:
        if request.path.startswith("/ingest/"):
            store.heard_from_device()

    @app.post("/ingest/heartbeat")
    def heartbeat() -> Response:
        return jsonify(sessions=store.etags())

    @app.get("/ingest/sessions/<session_id>")
    def holdings(session_id: str) -> Response:
        return jsonify(store.holdings(ingest_id(session_id)))

    @app.put("/ingest/sessions/<session_id>")
    def put_snapshot(session_id: str) -> Response:
        body = json_body()
        etag, snapshot = body.get("etag"), body.get("snapshot")
        if not isinstance(etag, str) or not isinstance(snapshot, dict):
            raise BadRequest('expected {"etag": <string>, "snapshot": <object>}')
        store.put_snapshot(ingest_id(session_id), etag, snapshot)
        return Response(status=204)

    @app.put("/ingest/sessions/<session_id>/wounds/<name>")
    def put_wound(session_id: str, name: str) -> Response:
        if not valid_name(name) or not name.lower().endswith(WOUND_SUFFIXES + (BOX_SUFFIX,)):
            raise BadRequest("not a wound image or .box file")
        time_ms = request.args.get("time", type=int)
        if time_ms is None or time_ms < 0:
            raise BadRequest("time (milliseconds) is required")
        store.put_wound(ingest_id(session_id), name, request.get_data(), time_ms)
        return Response(status=204)

    @app.put("/ingest/sessions/<session_id>/exports/<name>")
    def put_export(session_id: str, name: str) -> tuple[Response, int]:
        if name not in EXPORT_NAMES:
            raise BadRequest(f"exports are {', '.join(EXPORT_NAMES)}")
        offset, size = request.args.get("offset", type=int), request.args.get("size", type=int)
        if offset is None or size is None or not 0 <= offset <= size:
            raise BadRequest("offset and size (bytes, offset <= size) are required")
        session_id = ingest_id(session_id)
        try:
            status = store.put_export(session_id, name, offset, size, request.get_data())
        except UploadMismatch:
            return jsonify(store.export_status(session_id, name)), 409
        except ValueError as e:
            raise BadRequest(str(e))
        return jsonify(status), 200

    @app.errorhandler(HTTPException)
    def error(e: HTTPException) -> tuple[Response, int]:
        return jsonify(error=e.description), e.code or 500

    return app


def json_body() -> dict:
    """The request's JSON object, gunzipped if it says it is gzip-encoded."""
    data = request.get_data()
    if request.headers.get("Content-Encoding") == "gzip":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
                data = f.read(MAX_BODY + 1)
        except (OSError, EOFError):
            raise BadRequest("not gzip")
        if len(data) > MAX_BODY:
            raise RequestEntityTooLarge()
    try:
        body = json.loads(data)
    except ValueError:
        raise BadRequest("not JSON")
    if not isinstance(body, dict):
        raise BadRequest("expected a JSON object")
    return body


def no_cache(response: Any) -> Response:
    """Lets a client keep the response, but not use it again without asking (the ETag answers that)."""
    response.headers["Cache-Control"] = "no-cache"
    return response

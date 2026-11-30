"""The server's HTTP API: every URL the client uses, and what each does.

    POST /sessions                                start a session
    POST /sessions/<session_id>/stop              stop it, once everything is uploaded
    GET  /sessions/<session_id>/audio             how many bytes of audio the server holds
    PUT  /sessions/<session_id>/audio?offset=<n>  the audio stream's bytes from byte n
    GET  /sessions/<session_id>/video             how many video chunks the server holds
    PUT  /sessions/<session_id>/video/<chunk>     video chunk <chunk> (from 0), a whole MP4 file

Api.routes is served by a Listener (server/listener.py, which does the HTTP). The handlers call
the SessionManager (server/sessions.py) and a session's uploads (server/uploads.py), which know
nothing of HTTP. See the README's "Client API" section for the protocol as the client sees it.
"""

from collections.abc import Callable
from http import HTTPStatus

from common.log import get_logger
from server.listener import HttpError, Reply, Request, Route, whole_number
from server.services import WorkerServiceManager
from server.sessions import NotActive, SessionManager
from server.uploads import ChunkUnreadable, UploadClosed, UploadGap, UploadRejected

log = get_logger(__name__)

# What the uploads refuse, as HTTP statuses.
_REJECTED = {
    UploadGap: HTTPStatus.CONFLICT,  # past the end of what the server holds
    UploadClosed: HTTPStatus.GONE,  # the stream has finished
    ChunkUnreadable: HTTPStatus.UNPROCESSABLE_ENTITY,  # skipped, and counted
}


class Api:
    """The client's requests, mapped onto the sessions. An upload larger than max_audio_bytes /
    max_video_bytes is refused. `services` says which model services are up."""

    def __init__(self, sessions: SessionManager, services: WorkerServiceManager, max_audio_bytes: int,
                 max_video_bytes: int):
        self._sessions = sessions
        self._services = services
        self._max_audio_bytes = max_audio_bytes
        self._max_video_bytes = max_video_bytes
        # Every URL we serve.
        self.routes = [
            Route("POST", "/sessions",
                  "Starts a session (ending the one active), and says where to upload its audio and video.",
                  self.start_session),
            Route("POST", "/sessions/{session_id}/stop",
                  "Stops the session, once its audio and video are uploaded.", self.stop_session),
            Route("GET", "/sessions/{session_id}/audio",
                  "How many bytes of the session's audio the server holds.", self.get_audio),
            Route("PUT", "/sessions/{session_id}/audio",
                  "Stores the audio stream's bytes from ?offset=<n> on.", self.put_audio),
            Route("GET", "/sessions/{session_id}/video",
                  "How many of the session's video chunks the server holds.", self.get_video),
            Route("PUT", "/sessions/{session_id}/video/{chunk}",
                  "Stores video chunk <chunk>, a whole MP4 file.", self.put_video),
        ]

    # --- sessions --------------------------------------------------------------------------------

    def start_session(self, request: Request) -> Reply:
        try:
            session = self._sessions.start()
        except Exception as exc:
            raise HttpError(HTTPStatus.INTERNAL_SERVER_ERROR, f"could not start a session: {exc}") from exc
        base = f"http://{request.host}/sessions/{session.id}"
        return HTTPStatus.CREATED, {
            "session_id": session.id,
            # Where the client uploads: the address it reached us at.
            "audio_upload_url": f"{base}/audio",
            "video_upload_url": f"{base}/video",
            # The most bytes one upload may hold (more is refused with 413): the client cuts the audio
            # into pieces of at most max_audio_bytes, and keeps each video chunk under max_video_bytes.
            "max_audio_bytes": self._max_audio_bytes,
            "max_video_bytes": self._max_video_bytes,
            # Which services are up; a false means that service picks the session up only once it is back.
            "services": self._services.check(),
        }

    def stop_session(self, request: Request, session_id: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        try:
            session = self._sessions.stop(session_id)
        except NotActive as exc:
            raise HttpError(HTTPStatus.CONFLICT, str(exc)) from None
        # What the server holds of each, for the client to check against what it uploaded.
        return HTTPStatus.OK, {"session_id": session.id, "audio_received": session.audio.received,
                               "video_received": session.video.received}

    # --- uploads ---------------------------------------------------------------------------------

    def get_audio(self, request: Request, session_id: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        return HTTPStatus.OK, {"received": session.audio.received}

    def put_audio(self, request: Request, session_id: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        offset = whole_number(request.query.get("offset"), "offset")
        request.limit(self._max_audio_bytes)
        return _stored(lambda: session.audio.append(offset, request.body.read()))

    def get_video(self, request: Request, session_id: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        return HTTPStatus.OK, {"received": session.video.received}

    def put_video(self, request: Request, session_id: str, chunk: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        video = session.video
        number = whole_number(chunk, "the chunk number")
        request.limit(self._max_video_bytes)

        def store() -> int:
            if not video.wants(number):  # stored already (a retry): no need to receive it again
                return video.received
            path = video.incoming()
            try:
                request.body.save(path)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            return video.add(number, path)

        return _stored(store)


def _stored(store: Callable[[], int]) -> Reply:
    """Runs `store` (an upload), replying with what the server holds after it, or with what the
    upload refused."""
    try:
        return HTTPStatus.OK, {"received": store()}
    except UploadRejected as exc:
        raise HttpError(_REJECTED[type(exc)], str(exc), received=exc.received) from None
    except OSError as exc:
        log.error("could not store an upload: %s", exc)
        raise HttpError(HTTPStatus.INTERNAL_SERVER_ERROR, "could not store the upload") from None

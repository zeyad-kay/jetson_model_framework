"""The server's HTTP API: every URL the client uses, and what each does.

    POST /sessions                                start a session
    POST /sessions/<session_id>/stop              stop it, once everything is uploaded
    GET  /sessions/<session_id>/audio             how many bytes of audio the server holds
    PUT  /sessions/<session_id>/audio?offset=<n>  the audio stream's bytes from byte n
    GET  /sessions/<session_id>/video             how many video chunks the server holds
    PUT  /sessions/<session_id>/video/<chunk>     video chunk <chunk> (from 0), a whole MP4 file

Api.routes is served by a Listener (server/listener.py, which does the HTTP). The handlers call
the SessionManager (server/sessions.py) and a session's stores (server/uploads.py), which know
nothing of HTTP. See the README's "Client API" section for the protocol as the client sees it.
"""

from http import HTTPStatus

from common.log import get_logger
from server.listener import HttpError, Reply, Request, Route, whole_number
from server.services import WorkerServiceManager
from server.sessions import NotActive, SessionManager
from server.uploads import UploadStore, UploadClosed, UploadOutOfOrder, UploadRejected

log = get_logger(__name__)

# What the stores refuse, as HTTP statuses.
_REJECTED: dict[type[UploadRejected], HTTPStatus] = {
    UploadOutOfOrder: HTTPStatus.CONFLICT,  # not where what the server holds ends
    UploadClosed: HTTPStatus.GONE,  # the stream has finished
}


class Api:
    """The client's requests, mapped onto the sessions. An upload larger than max_audio_bytes /
    max_video_bytes is refused. `services` says which model services are up."""

    def __init__(self, sessions: SessionManager, services: WorkerServiceManager, max_audio_bytes: int,
                 max_video_bytes: int) -> None:
        self._sessions = sessions
        self._services = services
        self._max_audio_bytes = max_audio_bytes
        self._max_video_bytes = max_video_bytes
        # Every URL we serve.
        self.routes: list[Route] = [
            Route("POST", "/sessions",
                  "Starts a session (ending the one active), and says where to upload its audio and video.",
                  self.start_session),
            Route("POST", "/sessions/{session_id}/stop",
                  "Stops the session, once its audio and video are uploaded.", self.stop_session),
            Route("GET", "/sessions/{session_id}/audio",
                  "How many bytes of the session's audio the server holds.", self.get_audio_bytes),
            Route("PUT", "/sessions/{session_id}/audio",
                  "Stores the audio stream's bytes from ?offset=<n> on.", self.upload_audio),
            Route("GET", "/sessions/{session_id}/video",
                  "How many of the session's video chunks the server holds.", self.get_video_bytes),
            Route("PUT", "/sessions/{session_id}/video/{chunk}",
                  "Stores video chunk <chunk>, a whole MP4 file.", self.upload_video),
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
        return HTTPStatus.OK, {"session_id": session.id, "audio_received": session.audio.received(),
                               "video_received": session.video.received()}

    # --- uploads ---------------------------------------------------------------------------------

    def get_audio_bytes(self, request: Request, session_id: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        return HTTPStatus.OK, {"received": session.audio.received()}

    def upload_audio(self, request: Request, session_id: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        offset = whole_number(request.query.get("offset"), "offset")
        request.limit(self._max_audio_bytes)
        return self._store_upload(session.audio, offset, request)

    def get_video_bytes(self, request: Request, session_id: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        return HTTPStatus.OK, {"received": session.video.received()}

    def upload_video(self, request: Request, session_id: str, chunk: str) -> Reply:
        session = self._sessions.get(session_id)
        if session is None:
            raise HttpError(HTTPStatus.NOT_FOUND, "no such session")
        number = whole_number(chunk, "the chunk number")
        request.limit(self._max_video_bytes)
        return self._store_upload(session.video, number, request)

    @staticmethod
    def _store_upload(store: UploadStore, position: int, request: Request) -> Reply:
        """Stores the request's body in `store` at `position`, replying with what the server holds
        after it, or with what the store refused. An upload that isn't the next one (a gap, or a
        retry of what is stored) is refused with 409 without its body being read: the client
        uploads from `received`."""
        try:
            # Not the next piece: a gap, or a retry of a piece whose reply was lost. Refuse it before
            # reading the body (the listener then closes the connection), with `received` to resume
            # from. Raises UploadClosed (410) if the store takes no more uploads.
            if not store.is_valid(position):
                received = store.received()
                raise HttpError(HTTPStatus.CONFLICT, f"expected {store.what} from {received}", received=received)
            # Receive the body into a file of this request's own, without holding the store's lock:
            # a slow client delays only its own upload, and a body cut off (BodyCutOff) never
            # reaches the stream.
            path = store.temppath()
            try:
                request.body.save(path)
                # Under the lock: check the position again (a stale request for the same piece may
                # have been stored first: UploadOutOfOrder, 409), then store it durably. Only after
                # this may the reply acknowledge it.
                store.persist(position, path)
            finally:
                # Still here if it wasn't stored (refused, cut off, or failed), or if the store
                # copied it (audio) rather than moving it (video).
                path.unlink(missing_ok=True)
            return HTTPStatus.OK, {"received": store.received()}
        except UploadRejected as exc:
            raise HttpError(_REJECTED[type(exc)], str(exc), received=exc.received) from None
        except OSError as exc:
            log.error("could not store an upload: %s", exc)
            raise HttpError(HTTPStatus.INTERNAL_SERVER_ERROR, "could not store the upload") from None

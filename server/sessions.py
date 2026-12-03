import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Optional, Union

from common.io import done_marker, pcm_to_mp3, ts_to_mp4, write_done, write_json
from common.log import get_logger
from server.converters import AudioDecoder, RemuxProgress, VideoRemuxer
from server.uploads import AudioUploadStore, VideoUploadStore

log = get_logger(__name__)


class Session:
    """One session: its directory on disk, and the audio and video the client uploads to it.

    Sessions live at <sessions_dir>/<random_8_char_id>/ with audio, transcript,
    video and extractions subdirectories. Create one with Session.create().

    create() writes session.json ({"id", "created", "services"}), which marks the directory as a
    session for the services it names; they find it on disk.
    start() starts taking the uploads (see server/uploads.py) and converting them (see
    server/converters.py): `audio`, an AudioUploadStore, stored in audio/audio.aac and decoded to
    audio/audio.pcm as it comes by `audio_decoder`, and `video`, a VideoUploadStore, stored in
    video/chunks/ and remuxed onto video/video.ts chunk by chunk by `video_remuxer`. stop() ends
    both (the client stops a session only once it has uploaded all of it) and marks each
    recording complete once its output is finished (audio.pcm.done, video.ts.done; see
    common.io.done_marker). export() then converts the recordings to audio.mp3 and video.mp4
    (SessionManager runs it in the background). A session is used once: start, then stop.

    A session a previous run of the server left (load()) says what that run left of it
    (marked_complete, unexported), and abort() and remove_leftovers() tidy up after a crash.
    """

    def __init__(self, session_id: str, path: Path, sampling_rate: int) -> None:
        """The session at `path`. Its stores and converters carry on from what is on disk: nothing,
        for a new session; for one a previous run of the server died recording, where that run
        got to (see server/uploads.py and server/converters.py)."""
        self.id = session_id
        self.path = path
        self.sampling_rate = sampling_rate
        progress = RemuxProgress.read(self.video_dir)
        self.audio = AudioUploadStore(self.audio_aac)
        self.video = VideoUploadStore(self.video_chunks, converted=progress.chunks)
        self.audio_decoder = AudioDecoder(self.audio, self.audio_pcm, sampling_rate)
        self.video_remuxer = VideoRemuxer(self.video, self.video_ts, progress)

    @classmethod
    def load(cls, path: Union[str, Path], sampling_rate: int) -> "Session":
        """The session at `path`, made by an earlier run of the server: to see what that run left
        of it, or to carry on with it."""
        path = Path(path)
        return cls(path.name, path, sampling_rate)

    @classmethod
    def create(
        cls, sessions_dir: Union[str, Path], sampling_rate: int, services: Optional[list[str]] = None,
    ) -> "Session":
        """Makes a new session directory, with a unique random id, under sessions_dir, for the
        named services (None: every service)."""
        sessions_dir = Path(sessions_dir)
        sessions_dir.mkdir(parents=True, exist_ok=True)
        while True:
            session_id = secrets.token_hex(4)
            path = sessions_dir / session_id
            try:
                path.mkdir()
            except FileExistsError:
                continue
            break
        session = cls(session_id, path, sampling_rate)
        for directory in (session.audio_dir, session.transcript_dir, session.video_dir, session.extractions_dir):
            directory.mkdir()
        # Last, so a session.json names a directory that is ready.
        info: dict[str, Any] = {"id": session_id, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if services is not None:
            info["services"] = list(services)
        write_json(session.session_json, info)
        return session

    @property
    def session_json(self) -> Path:
        return self.path / "session.json"

    @property
    def audio_dir(self) -> Path:
        return self.path / "audio"

    @property
    def transcript_dir(self) -> Path:
        return self.path / "transcript"

    @property
    def video_dir(self) -> Path:
        return self.path / "video"

    @property
    def extractions_dir(self) -> Path:
        return self.path / "extractions"

    @property
    def audio_aac(self) -> Path:
        return self.audio_dir / "audio.aac"

    @property
    def audio_pcm(self) -> Path:
        return self.audio_dir / "audio.pcm"

    @property
    def audio_mp3(self) -> Path:
        return self.audio_dir / "audio.mp3"

    @property
    def video_chunks(self) -> Path:
        return self.video_dir / "chunks"

    @property
    def video_ts(self) -> Path:
        return self.video_dir / "video.ts"

    @property
    def video_mp4(self) -> Path:
        return self.video_dir / "video.mp4"

    @property
    def recordings(self) -> tuple[Path, Path]:
        """The recordings the services read, each marked complete once it is finished."""
        return self.audio_pcm, self.video_ts

    @property
    def exports(self) -> tuple[tuple[Path, Path], ...]:
        """Each recording, with what export() converts it to."""
        return (self.audio_pcm, self.audio_mp3), (self.video_ts, self.video_mp4)

    @property
    def marked_complete(self) -> bool:
        """Whether either recording is marked complete (by stop() or abort()): the session is no
        longer being recorded."""
        return any(done_marker(recording).exists() for recording in self.recordings)

    @property
    def unexported(self) -> bool:
        """Whether a recording is complete (marked so, and not empty) but not exported."""
        for recording, exported in self.exports:
            try:
                recorded = done_marker(recording).exists() and recording.stat().st_size > 0
            except OSError:  # no recording
                continue
            if recorded and not exported.exists():
                return True
        return False

    def last_change(self) -> float:
        """When the session's recordings (or, without any, its session.json) last changed."""
        paths = [self.session_json, self.audio_aac, self.audio_pcm, self.video_ts,
                 *self.video_chunks.glob("*.mp4")]
        times = []
        for path in paths:
            try:
                times.append(path.stat().st_mtime)
            except OSError:
                pass
        return max(times, default=0.0)

    def start(self) -> None:
        """Starts taking the uploads, and converting them as they come."""
        self.audio.open()
        self.video.open()
        self.audio_decoder.start()
        self.video_remuxer.start()

    def stop(self) -> None:
        """Ends the audio and the video with what has been uploaded: waits for each to finish
        converting it (see Converter.finish) and marks its recording complete with its status.
        Safe to call more than once.

        Both markers are written even if nothing was uploaded, so the services stop waiting for
        the files. Both stores are closed first, so both converters finish at once: the wait is
        as long as the slower of the two.
        """
        self.audio.close()
        self.video.close()
        write_done(self.audio_pcm, self.audio_decoder.finish())
        write_done(self.video_ts, self.video_remuxer.finish())

    def abort(self) -> list[Path]:
        """Marks the recordings that aren't marked complete {"status": "aborted"}, for a session
        a previous run of the server was cut off recording; returns the ones it marked. Without
        the markers the services would wait for the rest of them until they gave up on it."""
        unmarked = [recording for recording in self.recordings if not done_marker(recording).exists()]
        for recording in unmarked:
            write_done(recording, "aborted")
        if unmarked:
            log.warning("session %s was left recording by a previous run: marked %s aborted",
                        self.id, ", ".join(recording.name for recording in unmarked))
        return unmarked

    def remove_leftovers(self) -> None:
        """Deletes what an upload being received (.incoming-*) or a chunk being remuxed
        (video/.remux-*) left when a previous run of the server was cut off."""
        for directory, pattern in ((self.audio_dir, ".incoming-*"), (self.video_dir, ".incoming-*"),
                                   (self.video_dir, ".remux-*")):
            for leftover in directory.glob(pattern):
                leftover.unlink(missing_ok=True)

    def export(self, skip_existing: bool = False) -> bool:
        """Converts the recordings to audio/audio.mp3 and video/video.mp4, each written
        atomically (see common.io), so a file that exists is complete. Call once recording has
        stopped. skip_existing leaves an export that already exists alone.

        Tries both even if the first fails. True if both succeeded (or were skipped); failures are
        logged.
        """
        audio = ((skip_existing and self.audio_mp3.exists())
                 or pcm_to_mp3(self.audio_pcm, self.audio_mp3, self.sampling_rate, log))
        video = (skip_existing and self.video_mp4.exists()) or ts_to_mp4(self.video_ts, self.video_mp4, log)
        return audio and video


class NotActive(Exception):
    """Raised when stopping a session that isn't the active one."""


class SessionManager:
    """The server's sessions: one active at a time, and every session of this run.

    start() creates a session (ending the active one first) and stop() stops the active one;
    both are serialised by a lock, since requests arrive on separate connection threads. get()
    finds any session of this run, so an upload to a stopped one is told it has finished rather
    than that it doesn't exist.

    Stopping a session waits for both its converters to finish their output; its recordings are then
    exported (audio.mp3, video.mp4) in the background, one session at a time.

    open() deals with what the last run of the server left. If it died recording a session that
    changed within the last resume_window seconds (resumable), that session is active again: the
    client's uploads and stop go on as if the server had never gone, from what the server holds
    (the client uploads from the server's count). The other unfinished recordings are marked
    aborted (abort_unfinished), and what wasn't exported (unexported) is exported. close() stops
    the active session (waiting for its converters), lets the export under way finish and drops
    those queued: the next open() exports them.
    """

    def __init__(self, sessions_dir: Union[str, Path], sampling_rate: int, services: list[str],
                 resume_window: float = 0.0) -> None:
        self.sessions_dir = Path(sessions_dir)
        self._sampling_rate = sampling_rate
        self._services = services  # the services each session.json names
        self._resume_window = resume_window
        self._active: Optional[Session] = None
        self._lock = threading.Lock()
        self._all: dict[str, Session] = {}  # id -> session, every session of this run
        self._all_lock = threading.Lock()
        # One worker: exports run one after another, beside the recording of the next session.
        self._exporter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export")

    def start(self) -> Session:
        """Creates a session (the services find it on disk) and starts taking its uploads.

        A session still active is ended first, with what has been uploaded. If it can't
        be started, the new session is ended again and the exception raised.
        """
        with self._lock:
            if self._active is not None:
                log.info("session %s still active, ending it first", self._active.id)
                self._end_active()
            session = Session.create(self.sessions_dir, self._sampling_rate, services=self._services)
            log.info("created session %s", session.id)
            self._active = session
            with self._all_lock:
                self._all[session.id] = session
            try:
                session.start()
            except Exception:
                log.exception("could not start session %s", session.id)
                self._end_active(queue_export=False)
                raise
            return session

    def stop(self, session_id: str) -> Session:
        """Stops the active session, `session_id`: its audio and video end with what has been
        uploaded, and it returns once each has finished its output and is marked complete, which
        ends it on the services. Its export is then queued.

        Raises NotActive if session_id isn't the active session (there is none, or it has
        stopped, or another one has started since).
        """
        with self._lock:
            session = self._active
            if session is None or session.id != session_id:
                raise NotActive(f"session {session_id} isn't active" + (f"; {session.id} is" if session else ""))
            self._end_active()
            return session

    def get(self, session_id: str) -> Optional[Session]:
        """This run's session `session_id`; None if there is none."""
        with self._all_lock:
            return self._all.get(session_id)

    def _end_active(self, queue_export: bool = True) -> None:
        """Ends the active session (see Session.stop), waiting for both its converters to finish; then,
        if `queue_export`, queues its export."""
        session, self._active = self._active, None
        assert session is not None  # callers check there is one
        session.stop()
        log.info("stopped session %s (audio: %d bytes, video: %d chunks)", session.id,
                 session.audio.received(), session.video.received())
        if queue_export:
            self._queue_export(session)

    def _queue_export(self, session: Session, skip_existing: bool = False) -> None:
        """Exports a session's recordings in the background (see Session.export)."""
        try:
            self._exporter.submit(self._export_in_background, session, skip_existing)
        except RuntimeError:  # close() has shut the exporter down; the next open() exports it
            log.info("not exporting session %s: the server is stopping", session.id)

    def _export_in_background(self, session: Session, skip_existing: bool) -> None:
        """Runs on the export worker. Logs the outcome instead of raising."""
        try:
            if session.export(skip_existing):
                log.info("exported session %s", session.id)
            else:
                log.warning("session %s was not fully exported", session.id)
        except Exception:
            log.exception("exporting session %s failed", session.id)

    def open(self) -> None:
        """Before any session of this run exists: whatever is unfinished was left by the last run.
        The saved sessions are loaded once; what each says of itself is read from disk as it is
        asked (Session's properties), so unexported sees the markers abort_unfinished wrote."""
        saved = self.saved_sessions()
        resumed = self.resumable(saved)
        self.abort_unfinished(saved, keep=resumed)
        if resumed is not None:
            self._resume(resumed)
        for session in self.unexported(saved):
            log.info("session %s was not exported by a previous run; exporting it", session.id)
            self._queue_export(session, skip_existing=True)

    def _resume(self, session: Session) -> None:
        """Makes the session a previous run died recording (resumable) the active one again."""
        with self._lock:
            self._active = session
            with self._all_lock:
                self._all[session.id] = session
            try:
                session.start()
            except Exception:
                log.exception("could not carry on with session %s; ending it", session.id)
                self._end_active()
                return
        log.warning("session %s was being recorded when the server stopped: carrying on with it, "
                    "holding %d bytes of audio and %d video chunks", session.id,
                    session.audio.received(), session.video.received())

    # What the last run of the server left in sessions_dir (open(), which loads them once and
    # passes them to the others).

    def saved_sessions(self) -> list[Session]:
        """The sessions in sessions_dir (the directories with a session.json), by id, loaded:
        what earlier runs of the server left."""
        try:
            directories = sorted(self.sessions_dir.iterdir())
        except FileNotFoundError:
            return []
        return [Session.load(directory, self._sampling_rate) for directory in directories
                if (directory / "session.json").is_file()]

    def resumable(self, saved: list[Session], now: Optional[float] = None) -> Optional[Session]:
        """The session a previous run of the server died recording, to carry on with (one of
        `saved`, not started): the newest session (by when its session.json was written), if neither of its
        recordings is marked complete and they changed within the last resume_window seconds.
        None if there is none, or if resume_window is 0 (never carry on).

        Only the newest can have been recording: starting a session ends the one before. One that
        has been still for longer than resume_window is left to abort_unfinished: the client has
        given up on it by then, and the services too, if resume_window is at most their
        SESSION_ABANDON_TIMEOUT.
        """
        window = self._resume_window
        if window <= 0 or not saved:
            return None
        newest = max(saved, key=lambda session: session.session_json.stat().st_mtime)
        if newest.marked_complete:
            return None
        still = (time.time() if now is None else now) - newest.last_change()
        if still > window:
            log.info("session %s was left recording by a previous run, but has been still for %.0fs "
                     "(more than %gs): not carrying on with it", newest.id, still, window)
            return None
        return newest

    def abort_unfinished(self, saved: list[Session], keep: Optional[Session] = None) -> list[str]:
        """Aborts the `saved` sessions a previous run of the server left unfinished (Session.abort),
        except `keep` (the session the server carries on with, see resumable); returns the ids
        of the sessions it marked. What a cut-off upload or remux left is deleted, `keep`'s too.

        Called when the server starts, so no session is being recorded: a session whose
        audio.pcm or video.ts has no done marker was cut off by a crash or a kill.
        """
        aborted: list[str] = []
        for session in saved:
            session.remove_leftovers()
            if keep is not None and session.id == keep.id:
                continue
            if session.abort():
                aborted.append(session.id)
        return aborted

    def unexported(self, saved: list[Session]) -> list[Session]:
        """The `saved` sessions with a complete recording that hasn't been exported (Session.unexported).

        Called when the server starts (after abort_unfinished), for the sessions a previous run
        didn't export: cut off by a crash, killed while exporting, or still recording when the
        server was stopped.
        """
        return [session for session in saved if session.unexported]

    def close(self) -> None:
        """Ends the active session, if any, without exporting it (the next open() does), lets
        the export under way finish and drops the queued ones (the next open() exports them too)."""
        with self._lock:
            if self._active is not None:
                self._end_active(queue_export=False)  # the next open() exports it
        # Outside the lock: lets the export under way finish; the queued ones are dropped.
        self._exporter.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "SessionManager":
        self.open()
        return self

    def __exit__(self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException],
                 tb: Optional[TracebackType]) -> None:
        self.close()

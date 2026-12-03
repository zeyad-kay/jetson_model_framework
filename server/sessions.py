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

# The subdirectories every session has.
_SUBDIRS = ("audio", "transcript", "video", "extractions")
# The recordings the services read, relative to the session's directory.
_RECORDINGS = ("audio/audio.pcm", "video/video.ts")
# What each recording is exported to once it is complete, next to it.
_EXPORTS = {"audio/audio.pcm": "audio/audio.mp3", "video/video.ts": "video/video.mp4"}


def _sessions(sessions_dir: Union[str, Path]) -> list[Path]:
    """The session directories (those with a session.json) in sessions_dir, by name."""
    try:
        directories = sorted(Path(sessions_dir).iterdir())
    except FileNotFoundError:
        return []
    return [directory for directory in directories if (directory / "session.json").is_file()]


def _last_change(directory: Path) -> float:
    """When the session's recordings (or, without any, its session.json) last changed."""
    paths = [directory / "session.json", directory / "audio" / "audio.aac", directory / "audio" / "audio.pcm",
             directory / "video" / "video.ts", *(directory / "video" / "chunks").glob("*.mp4")]
    times = []
    for path in paths:
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            pass
    return max(times, default=0.0)


def resumable(sessions_dir: Union[str, Path], window: float, now: Optional[float] = None) -> Optional[Path]:
    """The session a previous run of the server died recording, to carry on with: the newest
    session (by when its session.json was written), if neither of its recordings is marked
    complete and they changed within the last `window` seconds. None if there is none, or if
    `window` is 0 (never carry on).

    Only the newest can have been recording: starting a session ends the one before. One that
    has been still for longer than `window` is left to abort_unfinished: the client has given
    up on it by then, and the services too, if `window` is at most their SESSION_ABANDON_TIMEOUT.
    """
    if window <= 0:
        return None
    directories = _sessions(sessions_dir)
    if not directories:
        return None
    newest = max(directories, key=lambda directory: (directory / "session.json").stat().st_mtime)
    if any(done_marker(newest / name).exists() for name in _RECORDINGS):
        return None
    still = (time.time() if now is None else now) - _last_change(newest)
    if still > window:
        log.info("session %s was left recording by a previous run, but has been still for %.0fs "
                 "(more than %gs): not carrying on with it", newest.name, still, window)
        return None
    return newest


def abort_unfinished(sessions_dir: Union[str, Path], keep: Optional[Path] = None) -> list[str]:
    """Marks the recordings a previous run of the server left unfinished complete, as
    {"status": "aborted"}, except `keep`'s (the session the server carries on with, see
    resumable); returns the ids of the sessions it marked.

    Called when the server starts, so no session is being recorded: a session (a directory
    with session.json) whose audio.pcm or video.ts has no done marker was cut off by a crash
    or a kill. Without the markers the services would wait for the rest of its recordings
    until they gave up on it. What a cut-off upload or remux left is deleted, `keep`'s too.
    """
    aborted: list[str] = []
    for directory in _sessions(sessions_dir):
        for pattern in ("*/.incoming-*", "video/.remux-*"):  # an upload being received, a chunk being remuxed
            for leftover in directory.glob(pattern):
                leftover.unlink(missing_ok=True)
        if keep is not None and directory.resolve() == Path(keep).resolve():
            continue
        unmarked = [directory / name for name in _RECORDINGS if not done_marker(directory / name).exists()]
        for path in unmarked:
            write_done(path, "aborted")
        if unmarked:
            aborted.append(directory.name)
            log.warning("session %s was left recording by a previous run: marked %s aborted",
                        directory.name, ", ".join(path.name for path in unmarked))
    return aborted


def export(directory: Union[str, Path], sampling_rate: int, skip_existing: bool = False) -> bool:
    """Converts a session's recordings to audio/audio.mp3 and video/video.mp4, each written
    atomically (see common.io), so a file that exists is complete. Call once recording has
    stopped. skip_existing leaves an export that already exists alone.

    Tries both even if the first fails. True if both succeeded (or were skipped); failures are
    logged.
    """
    directory = Path(directory)
    audio_pcm, audio_mp3 = directory / "audio" / "audio.pcm", directory / "audio" / "audio.mp3"
    video_ts, video_mp4 = directory / "video" / "video.ts", directory / "video" / "video.mp4"
    audio = (skip_existing and audio_mp3.exists()) or pcm_to_mp3(audio_pcm, audio_mp3, sampling_rate, log)
    video = (skip_existing and video_mp4.exists()) or ts_to_mp4(video_ts, video_mp4, log)
    return audio and video


def unexported(sessions_dir: Union[str, Path]) -> list[Path]:
    """The sessions with a complete recording that hasn't been exported: one that is marked
    complete, isn't empty, and has no export next to it.

    Called when the server starts (after abort_unfinished), for the sessions a previous run
    didn't export: cut off by a crash, killed while exporting, or still recording when the
    server was stopped.
    """
    out: list[Path] = []
    for directory in _sessions(sessions_dir):
        for recording, exported in _EXPORTS.items():
            path = directory / recording
            try:
                recorded = done_marker(path).exists() and path.stat().st_size > 0
            except OSError:  # no recording
                continue
            if recorded and not (directory / exported).exists():
                out.append(directory)
                break
    return out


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
    recording complete once its output is finished (audio.pcm.done, video.ts.done; see common.io.done_marker). export() (this module's) then converts the recordings to
    audio.mp3 and video.mp4; SessionManager runs it in the background. A session is used
    once: start, then stop.
    """

    def __init__(self, session_id: str, path: Path, sampling_rate: int) -> None:
        """The session at `path`. Its stores and converters carry on from what is on disk: nothing,
        for a new session; for one a previous run of the server died recording, where that run
        got to (see server/uploads.py and server/converters.py)."""
        self.id = session_id
        self.path = path
        progress = RemuxProgress.read(self.video_dir)
        self.audio = AudioUploadStore(self.audio_aac)
        self.video = VideoUploadStore(self.video_chunks, converted=progress.chunks)
        self.audio_decoder = AudioDecoder(self.audio, self.audio_pcm, sampling_rate)
        self.video_remuxer = VideoRemuxer(self.video, self.video_ts, progress)

    @classmethod
    def load(cls, path: Union[str, Path], sampling_rate: int) -> "Session":
        """The session at `path`, made by an earlier run of the server: to carry on with."""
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
        for name in _SUBDIRS:
            (path / name).mkdir()
        # Last, so a session.json names a directory that is ready.
        info: dict[str, Any] = {"id": session_id, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if services is not None:
            info["services"] = list(services)
        write_json(path / "session.json", info)
        return cls(session_id, path, sampling_rate)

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
    aborted, and what wasn't exported is exported. close() stops the active session (waiting for
    its converters), lets the export under way finish and drops those queued: the next open()
    exports them.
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
                self._end_active(export=False)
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

    def _end_active(self, export: bool = True) -> None:
        """Ends the active session (see Session.stop), waiting for both its converters to finish; then,
        if `export`, queues its export."""
        session, self._active = self._active, None
        assert session is not None  # callers check there is one
        session.stop()
        log.info("stopped session %s (audio: %d bytes, video: %d chunks)", session.id,
                 session.audio.received(), session.video.received())
        if export:
            self._queue_export(session.path)

    def _queue_export(self, directory: Path, skip_existing: bool = False) -> None:
        """Exports a session's recordings in the background (see export)."""
        try:
            self._exporter.submit(self._export, directory, skip_existing)
        except RuntimeError:  # close() has shut the exporter down; the next open() exports it
            log.info("not exporting session %s: the server is stopping", directory.name)

    def _export(self, directory: Path, skip_existing: bool) -> None:
        """Runs on the export worker. Logs the outcome instead of raising."""
        try:
            if export(directory, self._sampling_rate, skip_existing):
                log.info("exported session %s", directory.name)
            else:
                log.warning("session %s was not fully exported", directory.name)
        except Exception:
            log.exception("exporting session %s failed", directory.name)

    def open(self) -> None:
        """Before any session of this run exists: whatever is unfinished was left by the last run."""
        resumed = resumable(self.sessions_dir, self._resume_window)
        abort_unfinished(self.sessions_dir, keep=resumed)
        if resumed is not None:
            self._resume(resumed)
        for directory in unexported(self.sessions_dir):
            log.info("session %s was not exported by a previous run; exporting it", directory.name)
            self._queue_export(directory, skip_existing=True)

    def _resume(self, directory: Path) -> None:
        """Makes the session a previous run died recording the active one again."""
        session = Session.load(directory, self._sampling_rate)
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

    def close(self) -> None:
        with self._lock:
            if self._active is not None:
                self._end_active(export=False)  # the next open() exports it
        # Outside the lock: lets the export under way finish; the queued ones are dropped.
        self._exporter.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "SessionManager":
        self.open()
        return self

    def __exit__(self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException],
                 tb: Optional[TracebackType]) -> None:
        self.close()

import secrets
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

from common.io import done_marker, pcm_to_mp3, ts_to_mp4, write_done, write_json
from common.log import get_logger
from server.uploads import AudioUpload, VideoUpload, decoder_cmd, remux

log = get_logger(__name__)

# The subfolders every session has.
_SUBDIRS = ("audio", "transcript", "video", "extractions")
# The recordings the services read, relative to the session's folder.
_RECORDINGS = ("audio/audio.pcm", "video/video.ts")
# What each recording is exported to once it is complete, next to it.
_EXPORTS = {"audio/audio.pcm": "audio/audio.mp3", "video/video.ts": "video/video.mp4"}


def abort_unfinished(sessions_dir: Union[str, Path]) -> list[str]:
    """Marks the recordings a previous run of the server left unfinished complete, as
    {"status": "aborted"}; returns the ids of the sessions it marked.

    Called when the server starts, so no session is being recorded: a session (a folder
    with session.json) whose audio.pcm or video.ts has no done marker was cut off by a crash
    or a kill. Without the markers the services would wait for the rest of its recordings
    until they gave up on it.
    """
    aborted = []
    try:
        folders = sorted(Path(sessions_dir).iterdir())
    except FileNotFoundError:
        return aborted
    for folder in folders:
        if not (folder / "session.json").is_file():
            continue
        for leftover in (folder / "video").glob(".chunk-*"):  # a video chunk still being received
            leftover.unlink(missing_ok=True)
        unmarked = [folder / name for name in _RECORDINGS if not done_marker(folder / name).exists()]
        for path in unmarked:
            write_done(path, "aborted")
        if unmarked:
            aborted.append(folder.name)
            log.warning("session %s was left recording by a previous run: marked %s aborted",
                        folder.name, ", ".join(path.name for path in unmarked))
    return aborted


def export(folder: Union[str, Path], sampling_rate: int, skip_existing: bool = False) -> bool:
    """Converts a session's recordings to audio/audio.mp3 and video/video.mp4, each written
    atomically (see common.io), so a file that exists is complete. Call once recording has
    stopped. skip_existing leaves an export that already exists alone.

    Tries both even if the first fails. True if both succeeded (or were skipped); failures are
    logged.
    """
    folder = Path(folder)
    audio_pcm, audio_mp3 = folder / "audio" / "audio.pcm", folder / "audio" / "audio.mp3"
    video_ts, video_mp4 = folder / "video" / "video.ts", folder / "video" / "video.mp4"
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
    try:
        folders = sorted(Path(sessions_dir).iterdir())
    except FileNotFoundError:
        return []
    out = []
    for folder in folders:
        if not (folder / "session.json").is_file():
            continue
        for recording, exported in _EXPORTS.items():
            path = folder / recording
            try:
                recorded = done_marker(path).exists() and path.stat().st_size > 0
            except OSError:  # no recording
                continue
            if recorded and not (folder / exported).exists():
                out.append(folder)
                break
    return out


class Session:
    """One session: its folder on disk, and the audio and video the client uploads to it.

    Sessions live at <sessions_dir>/<random_8_char_id>/ with audio, transcript,
    video and extractions subdirectories. Create one with Session.create().

    create() writes session.json ({"id", "created", "services"}), which marks the folder as a
    session for the services it names; they find it on disk.
    start() starts taking the uploads (see server/uploads.py): `audio`, an AudioUpload, stored
    in audio/audio.aac and decoded to audio/audio.pcm as it comes, and `video`, a VideoUpload,
    appended to video/video.ts chunk by chunk. stop() ends both (the client stops a session
    only once it has uploaded all of it) and marks each recording complete once its output is
    finished (audio.pcm.done, video.ts.done; see common.io.done_marker). export() (this module's) then converts the recordings to
    audio.mp3 and video.mp4; SessionManager runs it in the background. A session is used
    once: start, then stop.
    """

    def __init__(self, session_id: str, path: Path, sampling_rate: int):
        self.id = session_id
        self.path = path
        self.audio = AudioUpload(self.audio_aac, self.audio_pcm, decoder_cmd(sampling_rate))
        self.video = VideoUpload(self.video_ts, remux)

    @classmethod
    def create(
        cls, sessions_dir: Union[str, Path], sampling_rate: int, services: Optional[list[str]] = None,
    ) -> "Session":
        """Makes a new session folder, with a unique random id, under sessions_dir, for the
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
        # Last, so a session.json names a folder that is ready.
        info = {"id": session_id, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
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
    def video_ts(self) -> Path:
        return self.video_dir / "video.ts"

    @property
    def video_mp4(self) -> Path:
        return self.video_dir / "video.mp4"

    def start(self) -> None:
        """Starts taking the uploads."""
        self.audio.start()
        self.video.start()

    def stop(self, on_done: Optional[Callable[[], None]] = None) -> None:
        """Ends the audio and the video with what has been uploaded. As each finishes, its
        recording is marked complete with its status (see Upload); once both have, on_done() is
        called. Returns without waiting. Safe to call more than once.

        Both markers are written even if nothing was uploaded, so the services stop waiting for
        the files.
        """
        lock, pending = threading.Lock(), [2]

        def marker(path: Path) -> Callable[[str], None]:
            def done(status: str) -> None:  # on the upload's thread
                write_done(path, status)
                with lock:
                    pending[0] -= 1
                    last = pending[0] == 0
                if last and on_done is not None:
                    on_done()
            return done

        self.audio.finish(marker(self.audio_pcm))
        self.video.finish(marker(self.video_ts))

    def join(self, timeout: Optional[float] = None) -> bool:
        """Waits for both uploads to finish (each for up to `timeout`); True if both have."""
        return self.audio.join(timeout) & self.video.join(timeout)


class NotActive(Exception):
    """Raised when stopping a session that isn't the active one."""


class SessionManager:
    """The server's sessions: one active at a time, and every session of this run.

    start() creates a session (ending the active one first) and stop() stops the active one;
    both are serialised by a lock, since requests arrive on separate connection threads. get()
    finds any session of this run, so an upload to a stopped one is told it has finished rather
    than that it doesn't exist.

    A stopped session's recordings are exported (audio.mp3, video.mp4) in the background, one
    session at a time, once both its uploads have finished, so stop() returns at once.

    open() deals with what the last run of the server left: it marks unfinished recordings
    aborted and exports what wasn't exported. close() stops the active session, waits for the
    uploads to finish, lets the export under way finish and drops those queued: the next open()
    exports them.
    """

    def __init__(self, sessions_dir: Union[str, Path], sampling_rate: int, services: list[str]):
        self.sessions_dir = Path(sessions_dir)
        self._sampling_rate = sampling_rate
        self._services = services  # the services each session.json names
        self._active: Optional[Session] = None
        self._lock = threading.Lock()
        self._all: dict[str, Session] = {}  # id -> session, every session of this run
        self._all_lock = threading.Lock()
        # One worker: exports run one after another, beside the recording of the next session.
        self._exporter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export")

    def start(self) -> Session:
        """Creates a session (the services find it on disk) and starts taking its uploads.

        A session still active is ended first, with what has been uploaded. If the uploads can't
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
        uploaded, each marked complete once its output is finished, which ends it on the
        services; its export is queued once both have.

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
        """Ends the active session (see Session.stop); once both its uploads have finished, and if
        `export`, its export is queued."""
        session, self._active = self._active, None
        session.stop(lambda: self._queue_export(session.path) if export else None)
        log.info("stopped session %s (audio: %d bytes, video: %d chunks)", session.id,
                 session.audio.received, session.video.received)

    def _queue_export(self, folder: Path, skip_existing: bool = False) -> None:
        """Exports a session's recordings in the background (see export)."""
        try:
            self._exporter.submit(self._export, folder, skip_existing)
        except RuntimeError:  # close() has shut the exporter down; the next open() exports it
            log.info("not exporting session %s: the server is stopping", folder.name)

    def _export(self, folder: Path, skip_existing: bool) -> None:
        """Runs on the export worker. Logs the outcome instead of raising."""
        try:
            if export(folder, self._sampling_rate, skip_existing):
                log.info("exported session %s", folder.name)
            else:
                log.warning("session %s was not fully exported", folder.name)
        except Exception:
            log.exception("exporting session %s failed", folder.name)

    def open(self) -> None:
        """Before any session of this run exists: whatever is unfinished was left by the last run."""
        abort_unfinished(self.sessions_dir)
        for folder in unexported(self.sessions_dir):
            log.info("session %s was not exported by a previous run; exporting it", folder.name)
            self._queue_export(folder, skip_existing=True)

    def close(self) -> None:
        with self._lock:
            if self._active is not None:
                self._end_active(export=False)  # the next open() exports it
            with self._all_lock:
                sessions = list(self._all.values())
            for session in sessions:
                if not session.join(timeout=60):
                    log.warning("session %s's uploads didn't finish", session.id)
        # Outside the lock: lets the export under way finish; the queued ones are dropped.
        self._exporter.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "SessionManager":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

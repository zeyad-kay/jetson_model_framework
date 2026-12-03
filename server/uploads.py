"""A session's audio and video as the client uploads them over HTTP: the raw stores.

Nothing is streamed: the client records to files and uploads them, so what it records while the
network is down is uploaded once it is back, however long the outage, and the server holds every
byte it acknowledged. Each session has two upload stores, and both work the same way (see
UploadStore): the client uploads each in order, and in the request each upload is stored as it came, on disk
before the reply. A converter (server/converters.py) turns what a store holds into the
recording the services read, on its own thread, as the store grows.

audio (AudioUploadStore)
    One continuous AAC stream in ADTS format (each frame carries its own header, so any byte
    range of the stream can be appended to the rest and decoded), uploaded in byte ranges, each
    with its offset in the stream, and appended to audio/audio.aac.

video (VideoUploadStore)
    A numbered series of self-contained MP4 files ("chunks"), each starting on a keyframe,
    stored as video/chunks/<n>.mp4 until it is converted.

Neither knows about HTTP: api.py maps the client's requests onto them, and listener.py serves
it.
"""

import os
import tempfile
import threading
from pathlib import Path
from typing import Optional, Union

from common.log import get_logger

log = get_logger(__name__)


class UploadRejected(Exception):
    """An upload the server refuses; `received` is what it holds."""

    def __init__(self, message: str, received: int) -> None:
        super().__init__(message)
        self.received = received


class UploadOutOfOrder(UploadRejected):
    """The upload doesn't start where what the server holds ends: a gap, or a retry of what is
    stored already."""


class UploadClosed(UploadRejected):
    """The store is closed: it takes no more uploads."""


# --- what both stores share -------------------------------------------------------------------

class UploadStore:
    """One stream of a session, uploaded in pieces, in order, each stored as it came (raw_path).

    What is stored is counted in the stream's units (bytes of audio, chunks of video), and each
    piece is uploaded at its position in those units: the next piece's is received(), where
    what is stored ends. In the request:

        is_valid(position)       whether a piece at `position` is the next one; if not, its body
                                 needn't be read. Raises UploadClosed unless the store is open
        temppath()               a new file to receive the piece into
        persist(position, path)  stores it: on disk (fsynced) when it returns, so a reply sent
                                 after it never acknowledges what a crash could lose

    open() starts taking uploads; close() ends them (UploadClosed from then on: the client stops
    a session only once it has uploaded all of it). The store's converter follows what is
    stored with wait_for_new_chunks().

    open() counts what the raw store holds already as stored: nothing for a new session; for a
    session a previous run of the server was recording when it died, what that run stored, so
    the client goes on uploading from there (it uploads from received(), whatever it was told
    before). Every piece is on disk before the reply that acknowledges it, so that is at least
    all the client was told is stored.

    Subclasses say how many units a piece of `size` bytes is (_units), and open the raw store,
    saying how much it holds (_open_store), store a piece in it (_write) and close it
    (_close_store), all under self._cond.
    """

    what: str = "store"  # what the store holds, for messages

    def __init__(self, raw_path: Union[str, Path]) -> None:
        self.raw_path = Path(raw_path)
        self.directory = self.raw_path.parent  # audio/ or video/: uploads are received here
        self.name = self.directory.parent.name  # for logs: the session's id
        self._cond = threading.Condition()
        self._received = 0
        self._opened = False
        self._closed = False

    def open(self) -> None:
        """Opens the raw store, counting what it holds already, and starts taking uploads. A no-op
        if opened (or closed) before."""
        with self._cond:
            if self._opened or self._closed:
                return
            self._received = self._open_store()
            self._opened = True
            if self._received:
                log.info("session %s's %s: %d stored by a previous run", self.name, self.what, self._received)

    def close(self) -> None:
        """Takes no more uploads, closes the raw store, and wakes the converter so it converts the
        rest and finishes. A no-op if closed before."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            if self._opened:
                self._close_store()
            self._cond.notify_all()

    def received(self) -> int:
        """How much is stored: bytes of audio, chunks of video. The next piece goes here."""
        with self._cond:
            return self._received

    def is_valid(self, position: int) -> bool:
        """Whether a piece at `position` is the next one, in order: it starts where what is stored
        ends. Raises UploadClosed unless the store is open."""
        with self._cond:
            self._check_open()
            return position == self._received

    def temppath(self) -> Path:
        """A new, empty file in the store's directory to receive a piece into, for persist()."""
        fd, path = tempfile.mkstemp(dir=self.directory, prefix=".incoming-")
        os.close(fd)
        return Path(path)

    def persist(self, position: int, path: Union[str, Path]) -> int:
        """Stores the piece at `path` (from temppath()) at `position`, and wakes the converter;
        returns how much is stored now. `path` may be moved or left: the caller deletes it if it
        is still there.

        Raises UploadOutOfOrder if the piece isn't the next one (is_valid() was, but another
        request has stored a piece since), UploadClosed unless the store is open, and OSError if
        it couldn't be stored (nothing of it is kept)."""
        path = Path(path)
        size = path.stat().st_size
        with self._cond:
            self._check_open()
            if position != self._received:
                raise UploadOutOfOrder(f"expected {self.what} from {self._received}", self._received)
            self._write(path)
            self._received += self._units(size)
            self._cond.notify_all()
            return self._received

    def wait_for_new_chunks(self, seen: int) -> Optional[int]:
        """For the converter: blocks until more than `seen` is stored, and returns how much is;
        None once the store is closed and all of it has been seen."""
        with self._cond:
            while True:
                if self._received > seen:
                    return self._received
                if self._closed:
                    return None
                self._cond.wait()

    def _check_open(self) -> None:
        """Under self._cond: raises UploadClosed unless the store takes uploads."""
        if self._closed or not self._opened:
            raise UploadClosed(f"the session's {self.what} is complete", self._received)

    # --- hooks

    def _units(self, size: int) -> int:
        """How many units (what received() counts) a piece of `size` bytes is."""
        raise NotImplementedError

    def _open_store(self) -> int:
        """Under self._cond: opens the raw store; returns how much it holds already (units)."""
        return 0

    def _write(self, path: Path) -> None:
        """Under self._cond: stores the piece at `path` durably; on failure, raises OSError and
        keeps nothing of it."""
        raise NotImplementedError

    def _close_store(self) -> None:
        """Under self._cond, once no more is stored: closes the raw store."""

class AudioUploadStore(UploadStore):
    """One session's audio: appends each upload to raw_path (audio/audio.aac). Its units are
    bytes: each upload is appended at its offset, the end of what is stored. What it holds is
    raw_path's length: a piece cut off by a crash leaves a start of it, the stream's next bytes."""

    what = "audio"

    def __init__(self, aac_path: Union[str, Path]) -> None:
        super().__init__(aac_path)
        self._fd: Optional[int] = None  # raw_path, open for writing (not O_APPEND: copy_file_range refuses it)
        self._size = 0  # raw_path's length: where the next piece goes

    def _units(self, size: int) -> int:
        return size

    def _open_store(self) -> int:
        self._fd = os.open(self.raw_path, os.O_WRONLY | os.O_CREAT, 0o644)
        self._size = os.lseek(self._fd, 0, os.SEEK_END)
        return self._size

    def _write(self, path: Path) -> None:
        """Appends the piece at `path` to raw_path, copied in the kernel (copy_file_range), and
        syncs it; on failure, cuts raw_path back to before it and raises OSError."""
        fd = self._fd
        assert fd is not None  # open
        end = self._size
        try:
            with open(path, "rb") as source:
                remaining = os.fstat(source.fileno()).st_size
                while remaining:
                    # Copies from the source's position (moved on), to raw_path at `end`.
                    copied = os.copy_file_range(source.fileno(), fd, remaining, offset_dst=end)
                    if copied == 0:
                        raise OSError(f"{path.name} ended {remaining} bytes early")
                    end += copied
                    remaining -= copied
            os.fsync(fd)
        except OSError:
            try:
                os.ftruncate(fd, self._size)
            except OSError:
                log.exception("could not cut %s back to %d bytes after a failed write", self.raw_path, self._size)
            raise
        self._size = end

    def _close_store(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

class VideoUploadStore(UploadStore):
    """One session's video: stores each uploaded MP4 chunk in raw_path (video/chunks/), chunk n
    as chunk_path(n), once chunks 0..n-1 are. Its units are chunks. The converter deletes each
    once it has converted it, so what it holds is the `converted` chunks the converter has
    recorded it converted (server/converters.py, RemuxProgress), and the chunks in raw_path from
    there on. A chunk is renamed into place whole, so one in raw_path is complete."""

    what = "video"

    def __init__(self, chunks_dir: Union[str, Path], converted: int = 0) -> None:
        super().__init__(chunks_dir)
        self.converted = converted

    def chunk_path(self, number: int) -> Path:
        """Where chunk `number` is stored until it is converted."""
        return self.raw_path / f"{number:06d}.mp4"

    def _units(self, size: int) -> int:
        return 1

    def _open_store(self) -> int:
        self.raw_path.mkdir(exist_ok=True)
        stored = self.converted
        while self.chunk_path(stored).exists():
            stored += 1
        return stored

    def _write(self, path: Path) -> None:
        with open(path, "rb") as f:
            os.fsync(f.fileno())
        os.replace(path, self.chunk_path(self._received))
        fd = os.open(self.raw_path, os.O_RDONLY)  # the rename, too
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

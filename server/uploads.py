"""A session's audio and video, uploaded by the client over HTTP as it records them.

Nothing is streamed: the client records to files and uploads them, so what it records while the
network is down is uploaded once it is back, however long the outage, and the server holds every
byte it acknowledged. Each session has two uploads, both followed by the services as they grow:

audio (AudioUpload)
    One continuous AAC stream in ADTS format (each frame carries its own header, so any byte
    range of the stream can be appended to the rest and decoded), uploaded in byte ranges, each
    with its offset in the stream. They are appended to audio/audio.aac, which one ffmpeg for
    the whole session decodes as it grows to the raw PCM the services read (audio/audio.pcm):
    a decoder per upload would lose the decoder's state at every boundary.

video (VideoUpload)
    A numbered series of self-contained MP4 files ("chunks"), each starting on a keyframe.
    Each is remuxed (no re-encoding) to MPEG-TS, its timestamps carrying on from the chunk
    before, and appended to video/video.ts, which the services read.

Neither knows about HTTP: api.py maps the client's requests onto them, and listener.py serves
it.
"""

import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Optional, Union

from common.log import get_logger

log = get_logger(__name__)


class UploadRejected(Exception):
    """An upload the server refuses; `received` is what it holds."""

    def __init__(self, message: str, received: int):
        super().__init__(message)
        self.received = received


class UploadGap(UploadRejected):
    """The upload starts past the end of what the server holds."""


class UploadClosed(UploadRejected):
    """The upload has finished: it takes no more."""


class ChunkUnreadable(UploadRejected):
    """A video chunk that isn't a readable MP4 with a video stream. It was skipped: `received`
    counts it, so the client goes on with the next one."""


# --- what both uploads share ------------------------------------------------------------------

class Upload:
    """What AudioUpload and VideoUpload share: how much is stored (`received`), and how the
    upload ends.

    finish() ends the upload with what it holds: the client stops a session only once it has
    uploaded all of it. Uploads after that are refused (UploadClosed). A thread then finishes
    the output and calls on_done(status): "ok", or "failed" if the output couldn't be written
    (e.g. the audio decoder failed; it holds what was written until then).
    Subclasses store uploads with _check() then _advance(), under self._cond, and may consume
    them on the thread (_consume) and finish their output there (_finish_output).
    """

    what = "upload"  # what the upload is, for messages

    def __init__(self, name: str):
        self.name = name  # for logs: the session's id
        self._cond = threading.Condition()
        self._received = 0
        self._closed = False  # takes no more uploads
        self._failed = False
        self._on_done: Optional[Callable[[str], None]] = None
        self._thread: Optional[threading.Thread] = None
        self.status: Optional[str] = None  # set once it has finished

    @property
    def received(self) -> int:
        """How much is stored: bytes of audio, chunks of video."""
        with self._cond:
            return self._received

    def start(self) -> None:
        """Opens the output and starts the upload's thread. A no-op if started."""
        with self._cond:
            if self._thread is not None:
                return
            self._open()
            self._thread = threading.Thread(target=self._run, name=f"{self.what}-{self.name}", daemon=True)
        self._thread.start()

    def finish(self, on_done: Callable[[str], None]) -> None:
        """Takes no more uploads, and calls on_done(status) once the output is finished. Returns at
        once. A no-op if called before; starts the upload if it wasn't."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._on_done = on_done
            self._cond.notify_all()
        self.start()

    def join(self, timeout: Optional[float] = None) -> bool:
        """Waits for the upload to finish; True if it has."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.status is not None

    def _check(self, position: int) -> None:
        """Under self._cond: raises UploadClosed if the upload takes no more, and UploadGap if
        `position` (a byte offset, a chunk number) is past the end of what is stored."""
        if self._closed or self._thread is None:
            raise UploadClosed(f"the session's {self.what} is complete", self._received)
        if position > self._received:
            raise UploadGap(f"expected {self.what} from {self._received}", self._received)

    def _advance(self, received: int) -> None:
        """Under self._cond: records that `received` is now stored."""
        self._received = received
        self._cond.notify_all()

    def _wait_for(self, seen: int) -> Optional[int]:
        """Blocks until more than `seen` is stored, and returns how much is; None once the upload
        has finished and all of it has been seen."""
        with self._cond:
            while True:
                if self._received > seen:
                    return self._received
                if self._closed:
                    return None
                self._cond.wait()

    def _run(self) -> None:
        seen = 0
        try:
            while (stored := self._wait_for(seen)) is not None:
                self._consume(seen, stored)
                seen = stored
        except Exception:
            log.exception("session %s's %s failed", self.name, self.what)
            self._failed = True
        finally:
            try:
                if not self._finish_output():
                    self._failed = True
            except Exception:
                log.exception("finishing session %s's %s failed", self.name, self.what)
                self._failed = True
            with self._cond:
                self._closed = True  # also after an unexpected error
                self.status = "failed" if self._failed else "ok"
                on_done, received = self._on_done, self._received
            log.info("session %s's %s finished (%s): %d received", self.name, self.what, self.status, received)
            if on_done is not None:
                try:
                    on_done(self.status)
                except Exception:
                    log.exception("finishing session %s's %s failed", self.name, self.what)

    # Hooks.

    def _open(self) -> None:
        """Under self._cond, from start(): opens the output."""

    def _consume(self, seen: int, stored: int) -> None:
        """On the thread: takes what was stored since `seen`, up to `stored`."""

    def _finish_output(self) -> bool:
        """On the thread, once the upload has ended: finishes and closes the output; True if it
        succeeded."""
        return True


# --- audio --------------------------------------------------------------------------------------

def decoder_cmd(sampling_rate: int) -> list[str]:
    """The ffmpeg that decodes the AAC stream on its stdin to 16-bit mono PCM on its stdout."""
    return [
        "ffmpeg", "-loglevel", "error",
        "-f", "aac", "-i", "pipe:0",
        "-vn", "-f", "s16le", "-ac", "1", "-ar", str(sampling_rate),
        "-flush_packets", "1",
        "pipe:1",
    ]


class AudioUpload(Upload):
    """One session's audio: appends uploads to aac_path and decodes it into pcm_path.

    append() stores an upload; it is on disk (fsynced) when append() returns, so a reply sent
    after it never acknowledges bytes a crash could lose. The thread feeds the stored bytes to
    the decoder (`decoder`, a command reading the stream on stdin and writing PCM to stdout),
    started on the first bytes: a session with no audio runs none, and has no pcm_path.
    """

    what = "audio"

    def __init__(self, aac_path: Union[str, Path], pcm_path: Union[str, Path], decoder: list[str]):
        self.aac_path = Path(aac_path)
        self.pcm_path = Path(pcm_path)
        super().__init__(self.aac_path.parent.parent.name)
        self._decoder = decoder
        self._file = None  # aac_path, open for appending
        self._source = None  # aac_path, open for reading by the thread
        self._proc: Optional[subprocess.Popen] = None

    def append(self, offset: int, data: bytes) -> int:
        """Stores the stream's bytes from `offset`; returns how many bytes are stored now.

        The part of `data` already stored is skipped. Raises UploadGap if offset is past the
        end of what is stored, UploadClosed once the upload has finished, and OSError if the
        bytes couldn't be written (nothing of them is then kept).
        """
        if offset < 0:
            raise ValueError("offset must be at least 0")
        with self._cond:
            self._check(offset)
            new = data[self._received - offset:]
            if new:
                try:
                    self._file.write(new)
                    self._file.flush()
                    os.fsync(self._file.fileno())
                except OSError:
                    _cut_back(self._file, self._received)
                    raise
                self._advance(self._received + len(new))
            return self._received

    def _open(self) -> None:
        self._file = open(self.aac_path, "ab")

    def _consume(self, seen: int, stored: int) -> None:
        if self._failed:
            return  # still taken in, so the upload can finish; nothing decodes it
        if self._source is None:
            self._source = open(self.aac_path, "rb")
        self._source.seek(seen)
        data = self._source.read(stored - seen)
        if self._proc is None:
            self._proc = self._start_decoder()
        try:
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except OSError as exc:  # it exited
            log.warning("the audio decoder for session %s stopped taking input: %s", self.name, exc)
            self._failed = True

    def _finish_output(self) -> bool:
        try:
            return self._proc is None or self._stop_decoder(self._proc)
        finally:
            with self._cond:
                self._file.close()
            if self._source is not None:
                self._source.close()

    def _start_decoder(self) -> subprocess.Popen:
        with open(self.pcm_path, "wb") as out:
            proc = subprocess.Popen(self._decoder, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.PIPE)
        log.info("decoding %s into %s (pid %d)", self.aac_path, self.pcm_path, proc.pid)
        threading.Thread(target=self._log_errors, args=(proc,), daemon=True).start()
        return proc

    def _stop_decoder(self, proc: subprocess.Popen) -> bool:
        """Closes the decoder's input, so it decodes the rest and exits; True if it succeeded."""
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            code = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            log.warning("the audio decoder for session %s didn't exit; killing it", self.name)
            proc.kill()
            proc.wait()
            return False
        if code != 0:
            log.warning("the audio decoder for session %s exited with code %s", self.name, code)
        return code == 0

    def _log_errors(self, proc: subprocess.Popen) -> None:
        for raw in proc.stderr:
            line = raw.decode(errors="replace").strip()
            if line:
                log.warning("audio decoder (%s): %s", self.name, line)


# --- video --------------------------------------------------------------------------------------

def remux(chunk: Path, offset: float, out: Path) -> Optional[float]:
    """Remuxes the video of `chunk` (an MP4) to MPEG-TS in `out`, its timestamps starting at
    `offset` seconds; returns the chunk's duration in seconds, or None if it can't be read."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration:format=duration", "-of", "json", str(chunk)],
        capture_output=True, text=True,
    )
    try:
        info = json.loads(probe.stdout) if probe.returncode == 0 else {}
        if not info.get("streams"):
            return None  # no video stream
        duration = info["streams"][0].get("duration") or info.get("format", {}).get("duration")
        duration = float(duration)
    except (TypeError, ValueError):
        return None
    # ffmpeg starts each input's timestamps at 0 (no -copyts); -output_ts_offset moves them on.
    result = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(chunk), "-map", "0:v:0", "-c:v", "copy",
         "-output_ts_offset", f"{offset:.6f}", "-f", "mpegts", str(out)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    if result.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        log.warning("remuxing %s failed: %s", chunk.name, result.stderr.decode(errors="replace").strip()[-300:])
        return None
    return duration


class VideoUpload(Upload):
    """One session's video: remuxes each uploaded MP4 chunk and appends it to ts_path.

    add() stores chunk n once chunks 0..n-1 are stored: remuxed to MPEG-TS with `remux`, its
    timestamps carrying on from the chunk before, and appended to ts_path (fsynced) before
    add() returns. ts_path is created with the first chunk, not before: the video service's
    reader times out on a file that exists without a readable video stream. A chunk that can't
    be read is skipped (ChunkUnreadable), kept as video/rejected/<n>.mp4 for inspection, and
    the video goes on without it.
    """

    what = "video"

    def __init__(self, ts_path: Union[str, Path], remux: Callable[[Path, float, Path], Optional[float]] = remux):
        self.ts_path = Path(ts_path)
        super().__init__(self.ts_path.parent.parent.name)
        self._remux = remux
        self._file = None  # ts_path, open for appending once the first chunk is in
        self._seconds = 0.0  # where the next chunk's timestamps start

    def incoming(self) -> Path:
        """A new, empty file next to ts_path to receive a chunk into, for add()."""
        fd, path = tempfile.mkstemp(dir=self.ts_path.parent, prefix=".chunk-", suffix=".mp4")
        os.close(fd)
        return Path(path)

    def wants(self, number: int) -> bool:
        """Whether chunk `number` is the one to store next; False if it is stored already.
        Raises UploadGap or UploadClosed, as add() would."""
        with self._cond:
            return self._wants(number)

    def _wants(self, number: int) -> bool:
        self._check(number)
        return number == self._received

    def add(self, number: int, chunk: Path) -> int:
        """Stores chunk `number`, an MP4 file at `chunk` (which add() deletes, or moves aside if it
        can't be read); returns how many chunks are stored now.

        A chunk stored already is skipped. Raises UploadGap if `number` is past the next chunk,
        UploadClosed once the upload has finished, ChunkUnreadable (after counting it) if it
        can't be read, and OSError if it couldn't be written (it isn't counted then).
        """
        chunk = Path(chunk)
        try:
            with self._cond:
                if not self._wants(number):
                    return self._received
                tmp = chunk.with_suffix(".ts")
                try:
                    duration = self._remux(chunk, self._seconds, tmp)
                    if duration is None:
                        self._reject(number, chunk)
                        self._advance(self._received + 1)
                        raise ChunkUnreadable(f"video chunk {number} isn't a readable MP4 with a video stream; "
                                              f"skipped", self._received)
                    self._append(tmp)
                finally:
                    tmp.unlink(missing_ok=True)
                self._seconds += duration
                self._advance(self._received + 1)
                return self._received
        finally:
            chunk.unlink(missing_ok=True)

    def _reject(self, number: int, chunk: Path) -> None:
        rejected = self.ts_path.parent / "rejected"
        log.warning("session %s's video chunk %d can't be read; skipped, kept in %s", self.name, number, rejected)
        try:
            rejected.mkdir(exist_ok=True)
            shutil.move(str(chunk), rejected / f"{number:06d}.mp4")
        except OSError as exc:
            log.warning("could not keep the unreadable chunk: %s", exc)

    def _append(self, ts: Path) -> None:
        """Appends `ts` to ts_path and syncs it; on failure, cuts ts_path back to before it."""
        if self._file is None:
            self._file = open(self.ts_path, "ab")
        size = self._file.tell()
        try:
            with open(ts, "rb") as source:
                shutil.copyfileobj(source, self._file, 1024 * 1024)
            self._file.flush()
            os.fsync(self._file.fileno())
        except OSError:
            _cut_back(self._file, size)
            raise

    def _finish_output(self) -> bool:
        with self._cond:
            if self._file is not None:
                self._file.close()
        return True


def _cut_back(file, size: int) -> None:
    """Cuts an open file back to `size` bytes, after a write that failed part way."""
    try:
        file.truncate(size)
    except (OSError, ValueError):
        log.exception("could not cut %s back to %d bytes after a failed write", file.name, size)

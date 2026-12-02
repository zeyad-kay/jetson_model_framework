"""Turns what a session's upload stores hold (server/uploads.py) into the recordings the services read,
each on its own thread, as the store grows.

audio (AudioDecoder)
    One ffmpeg for the whole session decodes audio/audio.aac, fed as it grows, to the raw PCM
    the services read (audio/audio.pcm): a decoder per upload would lose the decoder's state at
    every boundary.

video (VideoRemuxer)
    Each chunk is remuxed (no re-encoding) to MPEG-TS, its timestamps carrying on from the chunk
    before, and appended to video/video.ts, which the services read.

A converter that fails stops converting, but its store goes on storing the uploads: what was
stored is kept, so it can be converted again later.
"""

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

from common.log import get_logger
from server.uploads import AudioUploadStore, UploadStore, VideoUploadStore

log = get_logger(__name__)

class Converter:
    """Converts what `store` holds into output_path, on its own thread, as the store grows.

    start() starts the thread. finish() closes the store (if it isn't), waits for the thread to
    convert the rest and finish the output, and returns the status: "ok", or "failed" if the
    output couldn't be written (it holds what was written until then; what the store stored is
    kept).

    Subclasses convert what was stored since the last time (_commit_chunks_to_full_track) and
    finish the output (_finish_output), on the thread; either sets self._failed to fail.
    """

    def __init__(self, store: UploadStore, output_path: Union[str, Path]) -> None:
        self.store = store
        self.output_path = Path(output_path)
        self.directory = self.output_path.parent
        self.name = store.name  # for logs: the session's id
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._failed = False
        self.status: Optional[str] = None  # set once it has finished

    def start(self) -> None:
        """Starts the thread. A no-op if started."""
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self.commit_chunks_to_full_track,
                                            name=f"{self.store.what}-{self.name}", daemon=True)
            self._thread.start()

    def finish(self) -> str:
        """Closes the store (if it isn't), waits for the thread to convert what it holds and
        finish the output, and returns the status: "ok" or "failed". Called again, returns it
        again."""
        self.store.close()
        self.start()  # a no-op if started: one never started finishes at once
        thread = self._thread
        assert thread is not None  # start() has set it
        thread.join()
        assert self.status is not None  # set by the thread before it ends
        return self.status

    def commit_chunks_to_full_track(self) -> None:
        """The thread: converts what the store holds as it comes (_commit_chunks_to_full_track)
        until the store is closed and all of it is converted, then finishes the output
        (_finish_output) and sets `status`. A failure ends the conversion early; the store goes on
        storing."""
        seen = 0
        try:
            while not self._failed and (stored := self.store.wait_for_new_chunks(seen)) is not None:
                self._commit_chunks_to_full_track(seen, stored)
                seen = stored
        except Exception:
            log.exception("converting session %s's %s failed", self.name, self.store.what)
            self._failed = True
        finally:
            try:
                if not self._finish_output():
                    self._failed = True
            except Exception:
                log.exception("finishing session %s's %s failed", self.name, self.store.what)
                self._failed = True
            self.status = "failed" if self._failed else "ok"
            log.info("session %s's %s finished (%s): %d converted", self.name, self.store.what,
                     self.status, seen)

    def _commit_chunks_to_full_track(self, seen: int, stored: int) -> None:
        """On the thread: converts what the store stored since `seen`, up to `stored`, into the
        output; sets self._failed if it can't."""
        raise NotImplementedError

    def _finish_output(self) -> bool:
        """On the thread, once all is converted (or it failed): finishes and closes the output;
        True if it succeeded."""
        return True

class AudioDecoder(Converter):
    """Decodes the session's audio (audio.aac) into output_path (audio.pcm): feeds the stored
    bytes to one ffmpeg, started on the first bytes. A session with no audio runs none, and has
    no output_path."""

    def __init__(self, store: AudioUploadStore, pcm_path: Union[str, Path], sampling_rate: int) -> None:
        super().__init__(store, pcm_path)
        self.sampling_rate = sampling_rate
        self._source: Optional[BinaryIO] = None  # the store's raw_path, open for reading
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def _commit_chunks_to_full_track(self, seen: int, stored: int) -> None:
        if self._source is None:
            self._source = open(self.store.raw_path, "rb")
        self._source.seek(seen)
        data = self._source.read(stored - seen)
        if self._proc is None:
            self._proc = self._start_decoder()
        assert self._proc.stdin is not None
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
            if self._source is not None:
                self._source.close()

    @staticmethod
    def decoder_cmd(sampling_rate: int) -> list[str]:
        """The command that decodes ADTS AAC on its stdin to raw PCM on its stdout: 16-bit mono at
        sampling_rate Hz, written as it is decoded."""
        return [
            "ffmpeg", "-loglevel", "error",
            "-f", "aac", "-i", "pipe:0",
            "-vn", "-f", "s16le", "-ac", "1", "-ar", str(sampling_rate),
            "-flush_packets", "1",
            "pipe:1",
        ]

    def _start_decoder(self) -> subprocess.Popen[bytes]:
        with open(self.output_path, "wb") as out:
            proc = subprocess.Popen(self.decoder_cmd(self.sampling_rate), stdin=subprocess.PIPE, stdout=out,
                                    stderr=subprocess.PIPE)
        log.info("decoding %s into %s (pid %d)", self.store.raw_path, self.output_path, proc.pid)
        threading.Thread(target=self._log_errors, args=(proc,), daemon=True).start()
        return proc

    def _stop_decoder(self, proc: subprocess.Popen[bytes]) -> bool:
        """Closes the decoder's input, so it decodes the rest and exits; True if it succeeded."""
        try:
            if proc.stdin is not None:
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

    def _log_errors(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.decode(errors="replace").strip()
            if line:
                log.warning("audio decoder (%s): %s", self.name, line)

class VideoRemuxer(Converter):
    """Remuxes the session's video chunks onto output_path (video.ts), in turn, with remux(): each
    chunk's timestamps carry on from the chunk before, and it is appended to output_path
    (fsynced) and deleted. output_path is created with the first readable chunk, not before: the
    video service's reader times out on a file that exists without a readable video stream. A
    chunk that can't be read is skipped, kept as video/rejected/<n>.mp4 for inspection, and the
    video goes on without it. If output_path can't be written, the video fails, and the chunks
    from then on are only stored."""

    store: VideoUploadStore

    def __init__(self, store: VideoUploadStore, ts_path: Union[str, Path]) -> None:
        super().__init__(store, ts_path)
        # output_path, open for writing once the first chunk is in (not O_APPEND: copy_file_range
        # refuses it), and its length: where the next chunk goes.
        self._fd: Optional[int] = None
        self._size = 0
        self._seconds = 0.0  # where the next chunk's timestamps start

    @staticmethod
    def remux(chunk: Path, offset: float, out: Path) -> Optional[float]:
        """Remuxes the video of `chunk` (an MP4) to MPEG-TS in `out`, its timestamps starting at
        `offset` seconds; returns the chunk's duration in seconds, or None if it can't be read."""
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=duration:format=duration", "-of", "json", str(chunk)],
            capture_output=True, text=True,
        )
        try:
            info: dict[str, Any] = json.loads(probe.stdout) if probe.returncode == 0 else {}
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

    def _commit_chunks_to_full_track(self, seen: int, stored: int) -> None:
        """Remuxes chunks `seen` to `stored` - 1, in turn, onto output_path, deleting each. An
        unreadable chunk is set aside (_reject). If output_path can't be written, sets
        self._failed: that chunk and the ones after it are kept."""
        for number in range(seen, stored):
            chunk = self.store.chunk_path(number)
            tmp = self.directory / f".remux-{number:06d}.ts"
            try:
                duration = self.remux(chunk, self._seconds, tmp)
                if duration is None:
                    self._reject(number, chunk)
                    continue
                self._append_to_output(tmp)
            except OSError as exc:
                log.error("could not write session %s's video chunk %d to %s: %s", self.name, number,
                          self.output_path, exc)
                self._failed = True
                return
            finally:
                tmp.unlink(missing_ok=True)
            self._seconds += duration
            chunk.unlink(missing_ok=True)

    def _append_to_output(self, path: Path) -> None:
        """Appends the remuxed chunk at `path` to output_path (opened with the first one), copied in
        the kernel (copy_file_range), and syncs it; on failure, cuts output_path back to before it
        and raises OSError."""
        if self._fd is None:
            self._fd = os.open(self.output_path, os.O_WRONLY | os.O_CREAT, 0o644)
            self._size = os.lseek(self._fd, 0, os.SEEK_END)
        fd = self._fd
        end = self._size
        try:
            with open(path, "rb") as source:
                remaining = os.fstat(source.fileno()).st_size
                while remaining:
                    # Copies from the source's position (moved on), to output_path at `end`.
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
                log.exception("could not cut %s back to %d bytes after a failed write", self.output_path, self._size)
            raise
        self._size = end

    def _reject(self, number: int, chunk: Path) -> None:
        rejected = self.directory / "rejected"
        log.warning("session %s's video chunk %d can't be read; skipped, kept in %s", self.name, number, rejected)
        try:
            rejected.mkdir(exist_ok=True)
            shutil.move(str(chunk), rejected / chunk.name)
        except OSError as exc:
            log.warning("could not keep the unreadable chunk: %s", exc)

    def _finish_output(self) -> bool:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        try:
            self.store.raw_path.rmdir()  # once every chunk is remuxed
        except OSError:
            pass
        return True

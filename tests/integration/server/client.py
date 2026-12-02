"""The phone app's side of the server's HTTP API: starting and stopping sessions (ServerClient),
and recording and uploading a session's audio and video. Shared by the mock client
(tests/e2e/main.py) and the server's integration test (tests/integration/server/main.py).

It doubles as a reference client for the API (README, "Client API"). Here ffmpeg plays the app's
recorders:

audio   one continuous AAC stream (ADTS) written to a file that grows (audio_record_cmd).
        AudioUploader uploads what is new every `interval` seconds, from the server's count of
        the bytes it holds, which is the only pointer it keeps.
video   a series of self-contained MP4 files, each starting on a keyframe, a line added to a
        list (chunks.csv) as each is finished (video_record_cmd). VideoUploader uploads each
        finished chunk in turn, from the server's count of the chunks it holds.

The *_record_cmd commands encode any audio or video as the app does. The *_copy_cmd commands
replay media already encoded that way (an AAC file, H.264 video) without re-encoding it,
so what is uploaded is that media itself: the server's integration test compares what the
server makes of it with the ground truth for that media.

Only the standard library is used.
"""

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from testlog import log

# What video_record_cmd names the chunks and their list.
CHUNK_LIST = "chunks.csv"

# A reply from the server: (HTTP status, JSON body).
Reply = tuple[int, dict[str, Any]]


def audio_record_cmd(ffmpeg: str, source: Path, out: Path, seconds: Optional[float] = None,
                     realtime: bool = True) -> list[str]:
    """The ffmpeg command that records `source`'s audio to `out` as the app does: 16 kHz mono
    AAC-LC in ADTS, written as it is encoded. realtime paces it like a live mic (-re); without
    it, the file is written as fast as ffmpeg can. seconds: stop after that many.

    The app (sdtech_app's AudioRecordingEngine / StreamingEngine) records 16 kHz mono and asks
    its encoder for 128 kbps, more than AAC-LC carries at 16 kHz mono (6144 bits per 1024-sample
    frame: 96 kbps), so it gets the 96 kbps asked for here."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y"]
    if realtime:
        cmd.append("-re")
    cmd += ["-i", str(source), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "96k"]
    if seconds is not None:
        cmd += ["-t", f"{seconds:g}"]
    return cmd + ["-f", "adts", "-flush_packets", "1", str(out)]


def video_record_cmd(ffmpeg: str, source: Path, out_dir: Path, seconds: Optional[float] = None,
                     chunk_seconds: float = 2.0, realtime: bool = True) -> list[str]:
    """The ffmpeg command that records `source`'s video (not its audio) to out_dir as the app
    does: H.264 MP4 files of chunk_seconds each (chunk000000.mp4, ...), each starting on a
    keyframe, and chunks.csv, a line per chunk once it is finished. realtime paces it like a live
    camera (-re). seconds: stop after that many, looping the video if it is shorter."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y"]
    if realtime:
        cmd.append("-re")
    if seconds is not None:
        cmd += ["-stream_loop", "-1"]
    cmd += ["-i", str(source), "-map", "0:v:0",
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-bf", "0",
            "-force_key_frames", f"expr:gte(t,n_forced*{chunk_seconds:g})", "-sc_threshold", "0"]
    if seconds is not None:
        cmd += ["-t", f"{seconds:g}"]
    return cmd + ["-f", "segment", "-segment_time", f"{chunk_seconds:g}", "-segment_format", "mp4",
                  "-reset_timestamps", "1", "-segment_list", str(out_dir / CHUNK_LIST),
                  "-segment_list_type", "csv", str(out_dir / "chunk%06d.mp4")]


def audio_copy_cmd(ffmpeg: str, source: Path, out: Path, realtime: bool = True) -> list[str]:
    """The ffmpeg command that replays `source`, AAC in ADTS (as audio_record_cmd records it), to
    `out` as the app writes its recording: growing as it goes, paced like a live mic with
    realtime (-re). A stream copy: `out` ends up `source`, byte for byte."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y"]
    if realtime:
        cmd.append("-re")
    return cmd + ["-i", str(source), "-vn", "-c:a", "copy", "-f", "adts", "-flush_packets", "1", str(out)]


def video_copy_cmd(ffmpeg: str, source: Path, out_dir: Path, chunk_seconds: float = 2.0,
                   realtime: bool = True) -> list[str]:
    """The ffmpeg command that replays `source`, H.264 video, to MP4 chunks in out_dir as
    video_record_cmd records them (chunk000000.mp4, ..., and chunks.csv), paced like a live camera
    with realtime (-re). A stream copy: the chunks hold `source`'s frames, unchanged. A chunk can
    only start on a keyframe, so `source` needs one every chunk_seconds (video_record_cmd's
    -force_key_frames)."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y"]
    if realtime:
        cmd.append("-re")
    return cmd + ["-i", str(source), "-map", "0:v:0", "-c:v", "copy",
                  "-f", "segment", "-segment_time", f"{chunk_seconds:g}", "-segment_format", "mp4",
                  "-reset_timestamps", "1", "-segment_list", str(out_dir / CHUNK_LIST),
                  "-segment_list_type", "csv", str(out_dir / "chunk%06d.mp4")]


class UploadError(Exception):
    """The server refused an upload for good (e.g. 404, 410), or kept failing."""


def request(method: str, url: str, data: Optional[bytes] = None, timeout: float = 15.0,
            content_type: str = "application/octet-stream") -> Reply:
    """One HTTP request: (status, JSON body). Raises OSError (URLError included) if the server
    can't be reached."""
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": content_type} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read())
        except ValueError:
            body = {}
        return exc.code, body


class ServerClient:
    """Starts and stops sessions on the server at `base_url` (e.g. "http://192.168.4.1:8000")."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def start_session(self) -> Reply:
        """POST /sessions: (status, reply); 201 with session_id, audio_upload_url, video_upload_url,
        max_audio_bytes, max_video_bytes and services."""
        status, body = request("POST", f"{self.base_url}/sessions", b"", self.timeout)
        log.info("start session -> %s %s", status, body)
        return status, body

    def stop_session(self, session_id: str) -> Reply:
        """POST /sessions/<id>/stop, once everything is uploaded: (status, reply); 200 with
        audio_received and video_received, what the server holds."""
        status, body = request("POST", f"{self.base_url}/sessions/{session_id}/stop", b"", self.timeout)
        log.info("stop session %s -> %s %s", session_id, status, body)
        return status, body


class _Uploader:
    """What AudioUploader and VideoUploader share: the server's count (`received`) and retries."""

    def __init__(self, url: str, timeout: float, retries: int) -> None:
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.received = 0  # the server's count, as of its last reply

    def request(self, method: str, url: str, data: Optional[bytes] = None) -> Reply:
        """(HTTP status, JSON body). Raises OSError (URLError included) if the server can't be reached."""
        return request(method, url, data, self.timeout)

    def status(self) -> int:
        """Asks the server what it holds (GET); also sets `received`."""
        code, body = self.request("GET", self.url)
        if code != 200:
            raise UploadError(f"GET {self.url}: {code} {body}")
        self.received = body["received"]
        return self.received

    def _send(self, upload: Callable[[], Optional[Reply]]) -> int:
        """Calls upload() (the next upload from `received`; None if there is nothing to upload)
        until there is nothing left, and returns the server's count. Every reply's count is
        taken. A failed upload is retried after a growing pause, and the count asked for again
        first (the server may have stored it, and only the reply was lost)."""
        failures = 0
        while True:
            code: Optional[int]  # None: the server couldn't be reached
            body: dict[str, Any]
            try:
                reply = upload()
                if reply is None:
                    return self.received
                code, body = reply
            except OSError as exc:
                code, body = None, {"error": str(exc)}
            if code in (200, 409):  # 409: the server holds a different count
                self.received = body["received"]
                failures = 0
                continue
            if code in (404, 410):
                raise UploadError(f"the server refuses uploads to {self.url}: {code} {body}")
            failures += 1
            if failures > self.retries:
                raise UploadError(f"uploading to {self.url} kept failing: {code} {body}")
            pause = min(2 ** (failures - 1), 8)
            log.warning("upload failed (%s %s), retrying in %gs", code, body.get("error"), pause)
            time.sleep(pause)
            try:
                self.status()
            except (OSError, UploadError):
                pass

    def sync(self) -> int:
        """Uploads everything recorded past `received`; returns the server's count."""
        raise NotImplementedError

    def follow(self, recording: Callable[[], bool], interval: float, stop: Optional[threading.Event] = None) -> int:
        """Uploads what is new every `interval` seconds while recording() is true, then the rest;
        returns the server's final count. `stop` ends the waiting early (the rest is still
        uploaded)."""
        stop = stop or threading.Event()
        while recording() and not stop.is_set():
            stop.wait(interval)
            self.sync()
        return self.sync()


class AudioUploader(_Uploader):
    """Uploads `path`, a growing ADTS file, to `url` (start_session's audio_upload_url), at most
    `max_bytes` (start_session's max_audio_bytes) per request."""

    def __init__(self, url: str, path: Path, max_bytes: int = 1024 * 1024, timeout: float = 15.0, retries: int = 5) -> None:
        super().__init__(url, timeout, retries)
        self.path = Path(path)
        self.max_bytes = max_bytes

    def put(self, offset: int, data: bytes) -> Reply:
        """One upload (PUT), as is: (status, body). For tests of the protocol itself."""
        return self.request("PUT", f"{self.url}?offset={offset}", data)

    def sync(self) -> int:
        """Uploads everything in the file past `received`, at most max_bytes per request."""
        def upload() -> Optional[Reply]:
            with open(self.path, "rb") as f:
                f.seek(self.received)
                data = f.read(self.max_bytes)
            return self.put(self.received, data) if data else None
        return self._send(upload)


class VideoUploader(_Uploader):
    """Uploads the finished chunks in `chunks_dir` (see video_record_cmd) to `url`
    (start_session's video_upload_url)."""

    def __init__(self, url: str, chunks_dir: Path, timeout: float = 60.0, retries: int = 5) -> None:
        super().__init__(url, timeout, retries)
        self.chunks_dir = Path(chunks_dir)

    def finished(self) -> list[Path]:
        """The chunks the recorder has finished, in order."""
        try:
            lines = (self.chunks_dir / CHUNK_LIST).read_text().splitlines()
        except FileNotFoundError:
            return []
        return [self.chunks_dir / line.split(",")[0] for line in lines if line.strip()]

    def put(self, number: int, data: bytes) -> Reply:
        """One upload (PUT) of chunk `number`, as is: (status, body)."""
        return self.request("PUT", f"{self.url}/{number}", data)

    def sync(self) -> int:
        """Uploads every finished chunk past `received`, one per request."""
        def upload() -> Optional[Reply]:
            chunks = self.finished()
            if self.received >= len(chunks):
                return None
            return self.put(self.received, chunks[self.received].read_bytes())
        return self._send(upload)

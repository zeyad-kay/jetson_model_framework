"""Integration test for the server, on its own: drives its HTTP API as the phone app does,
records short clips and uploads their audio and video to it, and checks what it recorded and
how it answers.

Needs only the server running: no GPU and no model services.

    docker compose up -d server
    docker compose run --rm server_test
    docker compose run --rm server_test --seconds 10

Run it only while no real session is in progress: starting a session ends the one that is
active. Sessions made by the server name every model service in session.json, so any model
service that is running works on the test's sessions too (a few seconds of media each).
The session directories are left in place for inspection; their ids are in the log.

It checks only what needs the deployed server: its configuration, the sessions volume the
services share, and its own ffmpeg, fed media recorded as the app records it. The API's
replies, the upload stores and converters and the session manager are unit tested
(tests/unit/server/), and not again here. Checks, in order:

    recording   POST /sessions replies with upload URLs at the address the client reached
                and names the services the server is configured with, and session.json on
                the sessions volume does too. After recording --seconds of audio (AAC,
                uploaded every --upload-interval seconds) and of video (MP4 chunks of
                --chunk-seconds, each uploaded once finished) live, then stopping it once all
                of it is uploaded: by the stop's reply, the server holds all of both;
                audio/audio.aac is the recording byte for byte, audio/audio.pcm is it decoded
                in one go byte for byte (the server decoded it piece by piece as it came) and
                holds that much 16 kHz mono 16-bit audio, and video/video.ts every frame of
                the video, both marked complete {"status": "ok"}; audio.mp3 and video.mp4 are
                then exported in the background
    unreadable  what the server's converters make of uploads they can't read: audio that
                isn't AAC is marked failed, and an MP4 chunk that can't be read is set aside
                in video/rejected/, the video going on with the chunks around it

Output goes to a log file (testlog.py), with ffmpeg's; the exit code says whether every check
passed. Only the standard library, ffmpeg and ffprobe are used.
"""

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional, Union, cast

HERE = Path(__file__).resolve().parent
INTEGRATION = HERE.parent
sys.path.insert(0, str(INTEGRATION))
sys.path.insert(0, str(HERE))  # client.py
import testlog  # noqa: E402
from harness import Checks  # noqa: E402
from testlog import fail, log  # noqa: E402
from client import AudioUploader, ServerClient, VideoUploader, audio_record_cmd, request, video_record_cmd  # noqa: E402

# The clips the test records, as the phone's mic and camera (any audio at least --seconds long,
# and any video; it is looped). Kept out of git (tests/.gitignore): copy them in on a new machine.
AUDIO = HERE / "inputs" / "audio.mp3"
VIDEO = HERE / "inputs" / "video.mp4"
SERVICES = ("asr_service", "llm_extraction_service", "video_service")
SAMPLING_RATE = 16000  # the server's default SAMPLING_RATE
# Everything recorded is uploaded, so nothing is missed: the audio may only differ from the length
# recorded by AAC's frame size and encoder delay.
AUDIO_SLACK = 0.15


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def probe(path: Path) -> tuple[Optional[float], Optional[str]]:
    """(duration in seconds, first stream's codec) of a media file, by ffprobe; None where unknown."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_name",
         "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    info: dict[str, Any] = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
    container: dict[str, Any] = info.get("format") or {}
    try:
        duration = float(container["duration"])
    except (KeyError, TypeError, ValueError):
        duration = None
    streams: list[dict[str, Any]] = info.get("streams") or [{}]
    codec: Optional[str] = streams[0].get("codec_name")
    return duration, codec


def frames(path: Path) -> tuple[Optional[int], Optional[str]]:
    """(number of frames, codec) of a file's first video stream, by ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,nb_read_packets", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    info: dict[str, Any] = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
    streams: list[dict[str, Any]] = info.get("streams") or [{}]
    codec: Optional[str] = streams[0].get("codec_name")
    try:
        return int(streams[0]["nb_read_packets"]), codec
    except (KeyError, ValueError):
        return None, codec


def chunk_frames(chunks: list[Path]) -> int:
    """How many frames the recorded chunks hold altogether."""
    return sum(frames(chunk)[0] or 0 for chunk in chunks)


def pcm_seconds(path: Path) -> float:
    return path.stat().st_size / (2 * SAMPLING_RATE) if path.is_file() else 0.0


def decode_aac(ffmpeg: str, aac: Path) -> Optional[bytes]:
    """`aac` (ADTS) decoded in one go, fed on stdin, to the PCM the server makes of it as it is
    uploaded; None if it can't be decoded. The command is the server's decoder's
    (server/converters.py, AudioDecoder.decoder_cmd; keep the two the same): with the same
    ffmpeg, which the tests and server images both install from Ubuntu, the same bytes."""
    cmd = [ffmpeg, "-loglevel", "error",
           "-f", "aac", "-i", "pipe:0",
           "-vn", "-f", "s16le", "-ac", "1", "-ar", str(SAMPLING_RATE),
           "-flush_packets", "1",
           "pipe:1"]
    result = subprocess.run(cmd, input=aac.read_bytes(), capture_output=True)
    if result.returncode != 0:
        log.error("decoding %s failed: %s", aac.name, result.stderr.decode(errors="replace").strip()[-300:])
        return None
    return result.stdout


def first_difference(a: bytes, b: bytes) -> Optional[int]:
    """Where `a` and `b` first differ (the shorter one's length if it is the start of the
    other); None if they are the same."""
    if a == b:
        return None
    shorter = min(len(a), len(b))
    return next((i for i in range(shorter) if a[i] != b[i]), shorter)


def check_decoded(ffmpeg: str, aac: Path, session_dir: Path, checks: Checks) -> None:
    """The server stored the recording `aac` as it was, and decoded it, uploaded in pieces, to
    the same audio.pcm as decoding it in one go: every piece fed to its decoder once, in order."""
    stored = session_dir / "audio" / "audio.aac"
    checks.check(stored.is_file() and stored.read_bytes() == aac.read_bytes(),
                 "audio.aac is the recording, byte for byte")
    expected = decode_aac(ffmpeg, aac)
    if expected is None:
        checks.check(False, "audio.pcm can't be compared: the recording couldn't be decoded")
        return
    pcm_path = session_dir / "audio" / "audio.pcm"
    pcm = pcm_path.read_bytes() if pcm_path.is_file() else b""
    at = first_difference(expected, pcm)
    checks.check(at is None,
                 f"audio.pcm is the recording decoded in one go, byte for byte ({len(pcm)} bytes)" if at is None else
                 f"audio.pcm differs from the recording decoded in one go from byte {at} "
                 f"({at / (2 * SAMPLING_RATE):.3f}s in): {len(pcm)} bytes, expected {len(expected)}")


def record(args: argparse.Namespace, cmd: list[str], what: str) -> subprocess.Popen[bytes]:
    log.info("recording %s: %s", what, shlex.join(cmd))
    return subprocess.Popen(cmd, stderr=testlog.stream())


def record_audio(args: argparse.Namespace, out: Path, realtime: bool = True) -> subprocess.Popen[bytes]:
    """Starts recording --seconds of the test audio to `out` as the app does (AAC, ADTS)."""
    return record(args, audio_record_cmd(args.ffmpeg, args.audio_file, out, args.seconds, realtime), "audio")


def record_video(args: argparse.Namespace, out_dir: Path, realtime: bool = True) -> subprocess.Popen[bytes]:
    """Starts recording --seconds of the test video to MP4 chunks in out_dir, as the app does."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return record(args, video_record_cmd(args.ffmpeg, args.video_file, out_dir, args.seconds,
                                         args.chunk_seconds, realtime), "video")


def start(client: ServerClient, args: argparse.Namespace) -> tuple[str, Path, dict[str, Any]]:
    """Starts a session; returns its id, its directory and the start's reply. Ends the test if it
    can't be started."""
    status, reply = client.start_session()
    if status != 201 or not reply.get("session_id"):
        fail(f"could not start a session: {status} {reply}")
    session_id = reply["session_id"]
    return session_id, args.sessions_dir / session_id, reply


def check_started(client: ServerClient, session_id: str, session_dir: Path, reply: dict[str, Any],
                  checks: Checks) -> None:
    """The session, as deployed: its upload URLs are at the address the client reached the
    server at, and its reply and session.json, on the sessions volume, name the services the
    server is configured with (STATUS_DIR). The reply's other fields are unit tested."""
    base = f"{client.base_url}/sessions/{session_id}"
    urls = (reply.get("audio_upload_url"), reply.get("video_upload_url"))
    checks.check(urls == (f"{base}/audio", f"{base}/video"),
                 f"the session's upload URLs are at the address the server was reached at: {urls}")
    services = reply.get("services")
    named = cast(dict[str, Any], services) if isinstance(services, dict) else {}
    checks.check(set(named) == set(SERVICES), f"the start's reply names the configured services: {services}")
    info = read_json(session_dir / "session.json")
    listed = cast(dict[str, Any], info).get("services") if isinstance(info, dict) else None
    checks.check(listed == list(SERVICES), f"session.json is on the sessions volume and names them: {info}")


def stop(client: ServerClient, session_id: str, checks: Checks) -> dict[str, Any]:
    status, reply = client.stop_session(session_id)
    checks.check(status == 200 and reply.get("session_id") == session_id, f"session {session_id} is stopped")
    return reply


def wait_for_files(paths: list[Path], timeout: float) -> float:
    """Waits until every path exists; returns the seconds it took, or -1 on timeout."""
    start_time = time.monotonic()
    while not all(p.exists() for p in paths):
        if time.monotonic() - start_time > timeout:
            return -1
        time.sleep(0.1)
    return time.monotonic() - start_time


def check_marked(session_dir: Path, checks: Checks) -> None:
    """Both recordings are marked complete {"status": "ok"}, already: the server writes the
    markers once its converters have finished each recording, before it replies to the stop.
    "ok" means the server's ffmpeg converted the real media."""
    markers = [session_dir / f"{name}.done" for name in ("audio/audio.pcm", "video/video.ts")]
    for marker in markers:
        status = read_json(marker)
        checks.check(status == {"status": "ok"}, f"{marker.name[:-5]} is marked complete: {status}")


def check_recording(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    log.info("--- recording")
    session_id, session_dir, reply = start(client, args)
    log.info("session %s at %s", session_id, session_dir)
    check_started(client, session_id, session_dir, reply, checks)

    aac, chunks_dir = args.work_dir / f"{session_id}.aac", args.work_dir / f"{session_id}-video"
    audio_recorder, video_recorder = record_audio(args, aac), record_video(args, chunks_dir)
    audio = AudioUploader(reply["audio_upload_url"], aac, max_bytes=reply["max_audio_bytes"])
    video = VideoUploader(reply["video_upload_url"], chunks_dir)
    errors: list[str] = []

    def follow(uploader: Union[AudioUploader, VideoUploader], recorder: subprocess.Popen[bytes]) -> None:
        try:
            uploader.follow(lambda: recorder.poll() is None, args.upload_interval)
        except Exception as exc:
            errors.append(f"{type(uploader).__name__}: {exc}")

    threads = [threading.Thread(target=follow, args=(audio, audio_recorder)),
               threading.Thread(target=follow, args=(video, video_recorder))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    checks.check(not errors and audio_recorder.returncode == video_recorder.returncode == 0,
                 f"the recordings and their uploads ran to the end {errors or ''}")

    size, chunks = aac.stat().st_size, video.finished()
    reply = stop(client, session_id, checks)
    checks.check(reply.get("audio_received") == size and reply.get("video_received") == len(chunks),
                 f"the stop says the server holds all {size} bytes of audio and {len(chunks)} video chunks: {reply}")

    check_marked(session_dir, checks)
    check_decoded(args.ffmpeg, aac, session_dir, checks)
    seconds = pcm_seconds(session_dir / "audio" / "audio.pcm")
    checks.check(abs(seconds - args.seconds) <= AUDIO_SLACK,
                 f"audio.pcm holds {seconds:.2f}s of 16 kHz mono audio, the {args.seconds:g}s recorded")
    recorded = chunk_frames(chunks)
    count, codec = frames(session_dir / "video" / "video.ts")
    checks.check(codec == "h264" and count is not None and count == recorded
                 and abs(count / args.fps - args.seconds) < 0.1,
                 f"video.ts is {codec} with all {recorded} frames recorded ({count}, {(count or 0) / args.fps:.2f}s)")
    waited = wait_for_files([session_dir / "audio" / "audio.mp3", session_dir / "video" / "video.mp4"], args.timeout)
    checks.check(waited >= 0, f"the recordings were exported in the background, {waited:.1f}s after the stop's reply"
                 if waited >= 0 else f"the recordings weren't exported within {args.timeout:g}s")
    mp3, _ = probe(session_dir / "audio" / "audio.mp3")
    checks.check(mp3 is not None and abs(mp3 - seconds) < 0.5, f"audio.mp3 was exported ({mp3}s)")
    mp4, codec = probe(session_dir / "video" / "video.mp4")
    checks.check(mp4 is not None and codec == "h264" and abs(mp4 - args.seconds) < 0.2,
                 f"video.mp4 was exported ({mp4}s, {codec}): one continuous video, its chunks end to end")


def check_unreadable(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    """What the server's own converters (its ffmpeg) make of uploads they can't read: audio that
    isn't AAC, and an MP4 chunk that isn't one, between two real chunks. How the upload
    protocol refuses requests is unit tested (tests/unit/server/test_api.py)."""
    log.info("--- unreadable")
    session_id, session_dir, reply = start(client, args)
    chunks_dir = args.work_dir / f"{session_id}-video"
    if record_video(args, chunks_dir, realtime=False).wait() != 0:
        fail("could not record the video")
    audio = AudioUploader(reply["audio_upload_url"], args.work_dir / "unused.aac")
    video = VideoUploader(reply["video_upload_url"], chunks_dir)
    chunks = video.finished()
    codes = [audio.put(0, b"\xff" * 100)[0],  # filler bytes, not AAC
             video.put(0, chunks[0].read_bytes())[0],
             video.put(1, b"not an mp4")[0],
             video.put(2, chunks[1].read_bytes())[0]]
    checks.check(codes == [200] * 4, f"the uploads are stored, readable or not: {codes}")
    stop(client, session_id, checks)

    audio_status = read_json(session_dir / "audio" / "audio.pcm.done")
    checks.check(audio_status == {"status": "failed"},
                 f"the audio, which wasn't AAC, is marked failed: {audio_status}")
    video_status = read_json(session_dir / "video" / "video.ts.done")
    checks.check(video_status == {"status": "ok"}, f"the video is marked complete all the same: {video_status}")
    checks.check((session_dir / "video" / "rejected" / "000001.mp4").is_file(),
                 "the unreadable chunk was set aside in video/rejected/")
    checks.check(not (session_dir / "video" / "chunks").exists(), "every other chunk was remuxed and deleted")
    count, _ = frames(session_dir / "video" / "video.ts")
    expected = chunk_frames(chunks[:2])
    checks.check(count == expected, f"video.ts holds the two readable chunks' {expected} frames ({count})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="server address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="server port (default: 8000)")
    parser.add_argument("--sessions-dir", type=Path, default=Path("/sessions"),
                        help="the server's sessions directory, as seen here (default: /sessions)")
    parser.add_argument("--audio-file", type=Path, default=AUDIO, help=f"audio to record (default: {AUDIO})")
    parser.add_argument("--video-file", type=Path, default=VIDEO,
                        help=f"video to record, looped as needed (default: {VIDEO})")
    parser.add_argument("--seconds", type=float, default=6.0,
                        help="seconds of audio and video each recording lasts (default: 6)")
    parser.add_argument("--upload-interval", type=float, default=2.0,
                        help="seconds between uploads while recording (default: 2)")
    parser.add_argument("--chunk-seconds", type=float, default=2.0,
                        help="seconds of video in each MP4 chunk (default: 2)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds to wait for a reply, and for the exports (default: 60)")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg binary to record with (default: ffmpeg)")
    testlog.add_args(parser)
    args = parser.parse_args()
    if args.seconds < 2 * args.chunk_seconds:
        parser.error("--seconds must be at least two --chunk-seconds")  # check_unreadable uploads two
    testlog.setup("server", args.test_log_dir)
    for path in (args.audio_file, args.video_file):
        if not path.is_file():
            fail(f"no such file: {path}")
    if not args.sessions_dir.is_dir():
        fail(f"no such directory: {args.sessions_dir}")
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=r_frame_rate", "-of", "csv=p=0", str(args.video_file)], capture_output=True, text=True)
    try:
        num, den = (int(x) for x in result.stdout.strip().split("/"))
        args.fps = num / den
    except ValueError:
        fail(f"could not read the frame rate of {args.video_file}")

    checks = Checks()
    work_dir = tempfile.TemporaryDirectory(prefix="server_test-")  # the recordings, as the app keeps them
    args.work_dir = Path(work_dir.name)
    client = ServerClient(f"http://{args.host}:{args.port}", args.timeout)
    try:
        request("GET", client.base_url, timeout=args.timeout)
    except OSError as exc:
        fail(f"could not reach the server at {client.base_url}: {exc}")
    try:
        check_recording(args, client, checks)
        check_unreadable(args, client, checks)
    finally:
        work_dir.cleanup()

    if checks.failed:
        fail(f"{checks.failed} check(s) failed")
    log.info("all checks passed")


if __name__ == "__main__":
    main()

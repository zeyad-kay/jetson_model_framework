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
The session folders are left in place for inspection; their ids are in the log.

Checks, in order:

    protocol    an unknown URL gets 404 with the routes there are, a known one with another
                method 405, and a stop of an unknown session 404
    recording   POST /sessions replies 201 with the session's id, its upload URLs and which
                services are up; the folder has its subfolders and session.json. After
                recording --seconds of audio (AAC, uploaded every --upload-interval seconds)
                and of video (MP4 chunks of --chunk-seconds, each uploaded once finished)
                live, then stopping it once all of it is uploaded: audio/audio.pcm holds
                that much 16 kHz mono 16-bit audio and video/video.ts every frame of the
                video, both marked complete {"status": "ok"}, and audio.mp3 and video.mp4
                were exported (in the background, after the reply)
    uploads     the upload protocol's replies, for audio and video: the count, a retry
                taken once, a gap refused (409) with the count, a bad offset (400), an
                unreadable chunk skipped (422) with the count, an unknown session (404),
                and an upload after the end (410)
    replacing   starting a session while one is active ends that one first: its
                recordings are marked complete, and stopping it is refused (409)
    no session  stopping a session once none is active is refused (409)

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
from typing import Optional

INTEGRATION = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(INTEGRATION))
import testlog  # noqa: E402
from harness import Checks  # noqa: E402
from testlog import fail, log  # noqa: E402
from client import AudioUploader, ServerClient, VideoUploader, audio_record_cmd, request, video_record_cmd  # noqa: E402

AUDIO = INTEGRATION / "asr" / "inputs" / "audio.mp3"
VIDEO = INTEGRATION / "video" / "inputs" / "video_short.mp4"
SERVICES = ("asr_service", "llm_extraction_service", "video_service")
SUBDIRS = ("audio", "transcript", "video", "extractions")
SAMPLING_RATE = 16000  # the server's default SAMPLING_RATE
# Everything recorded is uploaded, so nothing is missed: the audio may only differ from the length
# recorded by AAC's frame size and encoder delay.
AUDIO_SLACK = 0.15


def read_json(path: Path):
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
    info = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
    try:
        duration = float(info.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    streams = info.get("streams") or [{}]
    return duration, streams[0].get("codec_name")


def frames(path: Path) -> tuple[Optional[int], Optional[str]]:
    """(number of frames, codec) of a file's first video stream, by ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,nb_read_packets", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    streams = (json.loads(result.stdout or "{}") if result.returncode == 0 else {}).get("streams") or [{}]
    try:
        return int(streams[0]["nb_read_packets"]), streams[0].get("codec_name")
    except (KeyError, ValueError):
        return None, streams[0].get("codec_name")


def chunk_frames(chunks: list[Path]) -> int:
    """How many frames the recorded chunks hold altogether."""
    return sum(frames(chunk)[0] or 0 for chunk in chunks)


def pcm_seconds(path: Path) -> float:
    return path.stat().st_size / (2 * SAMPLING_RATE) if path.is_file() else 0.0


def record(args: argparse.Namespace, cmd: list[str], what: str) -> subprocess.Popen:
    log.info("recording %s: %s", what, shlex.join(cmd))
    return subprocess.Popen(cmd, stderr=testlog.stream())


def record_audio(args: argparse.Namespace, out: Path, realtime: bool = True) -> subprocess.Popen:
    """Starts recording --seconds of the test audio to `out` as the app does (AAC, ADTS)."""
    return record(args, audio_record_cmd(args.ffmpeg, args.audio_file, out, args.seconds, realtime), "audio")


def record_video(args: argparse.Namespace, out_dir: Path, realtime: bool = True) -> subprocess.Popen:
    """Starts recording --seconds of the test video to MP4 chunks in out_dir, as the app does."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return record(args, video_record_cmd(args.ffmpeg, args.video_file, out_dir, args.seconds,
                                         args.chunk_seconds, realtime), "video")


def start(client: ServerClient, args: argparse.Namespace, checks: Checks) -> tuple[str, Path, dict]:
    """Starts a session, checking the reply; returns the session's id, its folder and the reply."""
    status, reply = client.start_session()
    if status != 201 or not reply.get("session_id"):
        fail(f"could not start a session: {status} {reply}")
    session_id = reply["session_id"]
    for kind in ("audio", "video"):
        url = reply.get(f"{kind}_upload_url", "")
        checks.check(url.startswith("http://") and url.endswith(f"/sessions/{session_id}/{kind}"),
                     f"starting a session gives the URL to upload its {kind} to: {url}")
        limit = reply.get(f"max_{kind}_bytes")
        checks.check(isinstance(limit, int) and limit > 0, f"and the most bytes one {kind} upload may hold: {limit}")
    services = reply.get("services")
    checks.check(isinstance(services, dict) and set(services) == set(SERVICES)
                 and all(isinstance(up, bool) for up in services.values()),
                 f"and says which services are up: {services}")
    return session_id, args.sessions_dir / session_id, reply


def stop(client: ServerClient, session_id: str, checks: Checks) -> dict:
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


def check_marked(session_dir: Path, checks: Checks, timeout: float = 10.0) -> None:
    """Both recordings are marked complete {"status": "ok"}, within `timeout` seconds (each marker
    comes once its upload has finished, a moment after the stop's reply)."""
    markers = [session_dir / f"{name}.done" for name in ("audio/audio.pcm", "video/video.ts")]
    wait_for_files(markers, timeout)
    for marker in markers:
        status = read_json(marker)
        checks.check(status == {"status": "ok"}, f"{marker.name[:-5]} is marked complete: {status}")


def check_protocol(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    log.info("--- protocol")
    status, body = request("GET", f"{client.base_url}/elsewhere")
    checks.check(status == 404 and "POST /sessions" in (body.get("routes") or {}),
                 f"an unknown URL gets 404 with the routes there are: {status}")
    status, body = request("GET", f"{client.base_url}/sessions")
    checks.check(status == 405, f"a known URL with another method gets 405: {status} {body}")
    status, body = client.stop_session("nosuchid")
    checks.check(status == 404, f"a stop of an unknown session gets 404: {body}")


def check_recording(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    log.info("--- recording")
    session_id, session_dir, reply = start(client, args, checks)
    log.info("session %s at %s", session_id, session_dir)
    info = read_json(session_dir / "session.json")
    checks.check(isinstance(info, dict) and info.get("id") == session_id and bool(info.get("created"))
                 and info.get("services") == list(SERVICES),
                 f"session.json names the session and its services: {info}")
    checks.check(all((session_dir / sub).is_dir() for sub in SUBDIRS), f"the folder has {', '.join(SUBDIRS)}")

    aac, chunks_dir = args.work_dir / f"{session_id}.aac", args.work_dir / f"{session_id}-video"
    audio_recorder, video_recorder = record_audio(args, aac), record_video(args, chunks_dir)
    audio = AudioUploader(reply["audio_upload_url"], aac, max_bytes=reply["max_audio_bytes"])
    video = VideoUploader(reply["video_upload_url"], chunks_dir)
    errors = []

    def follow(uploader, recorder) -> None:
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
    checks.check(audio.received == size, f"the server holds all {size} bytes of the audio ({audio.received})")
    checks.check(video.received == len(chunks), f"and all {len(chunks)} video chunks ({video.received})")
    reply = stop(client, session_id, checks)
    checks.check(reply.get("audio_received") == size and reply.get("video_received") == len(chunks),
                 f"the stop says the server has all of both: {reply}")

    check_marked(session_dir, checks)
    seconds = pcm_seconds(session_dir / "audio" / "audio.pcm")
    checks.check(abs(seconds - args.seconds) <= AUDIO_SLACK,
                 f"audio.pcm holds {seconds:.2f}s of 16 kHz mono audio, the {args.seconds:g}s recorded")
    recorded = chunk_frames(chunks)
    count, codec = frames(session_dir / "video" / "video.ts")
    checks.check(codec == "h264" and count == recorded and abs(count / args.fps - args.seconds) < 0.1,
                 f"video.ts is {codec} with all {recorded} frames recorded ({count}, {count and count / args.fps:.2f}s)")
    waited = wait_for_files([session_dir / "audio" / "audio.mp3", session_dir / "video" / "video.mp4"], args.timeout)
    checks.check(waited >= 0, f"the recordings were exported in the background, {waited:.1f}s after the stop's reply"
                 if waited >= 0 else f"the recordings weren't exported within {args.timeout:g}s")
    mp3, _ = probe(session_dir / "audio" / "audio.mp3")
    checks.check(mp3 is not None and abs(mp3 - seconds) < 0.5, f"audio.mp3 was exported ({mp3}s)")
    mp4, codec = probe(session_dir / "video" / "video.mp4")
    checks.check(mp4 is not None and codec == "h264" and abs(mp4 - args.seconds) < 0.2,
                 f"video.mp4 was exported ({mp4}s, {codec}): one continuous video, its chunks end to end")


def check_uploads(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    log.info("--- uploads")
    session_id, session_dir, reply = start(client, args, checks)
    audio = AudioUploader(reply["audio_upload_url"], args.work_dir / "unused.aac")
    checks.check(audio.status() == 0, "the server holds no audio yet")
    code, body = audio.put(0, b"\xff" * 100)
    checks.check((code, body) == (200, {"received": 100}), f"an audio upload is stored: {code} {body}")
    code, body = audio.put(50, b"\xff" * 100)
    checks.check((code, body) == (200, {"received": 150}),
                 f"one that overlaps is stored from where the server's copy ends: {code} {body}")
    code, body = audio.put(0, b"\xff" * 100)
    checks.check((code, body) == (200, {"received": 150}), f"a retry is taken once: {code} {body}")
    code, body = audio.put(500, b"\xff" * 10)
    checks.check(code == 409 and body.get("received") == 150, f"a gap is refused with the count: {code} {body}")
    code, body = audio.request("PUT", f"{audio.url}?offset=-5", b"\xff")
    checks.check(code == 400, f"a bad offset is refused: {code} {body}")

    chunks_dir = args.work_dir / f"{session_id}-video"
    if record_video(args, chunks_dir, realtime=False).wait() != 0:
        fail("could not record the video")
    video = VideoUploader(reply["video_upload_url"], chunks_dir)
    chunks = video.finished()
    checks.check(video.status() == 0, "the server holds no video yet")
    code, body = video.put(0, chunks[0].read_bytes())
    checks.check((code, body) == (200, {"received": 1}), f"a video chunk is stored: {code} {body}")
    code, body = video.put(0, chunks[0].read_bytes())
    checks.check((code, body) == (200, {"received": 1}), f"a retry is taken once: {code} {body}")
    code, body = video.put(3, chunks[1].read_bytes())
    checks.check(code == 409 and body.get("received") == 1, f"a gap is refused with the count: {code} {body}")
    code, body = video.put(1, b"not an mp4")
    checks.check(code == 422 and body.get("received") == 2,
                 f"an unreadable chunk is skipped, and counted: {code} {body}")
    checks.check((session_dir / "video" / "rejected" / "000001.mp4").is_file(), "and kept aside in video/rejected/")
    code, body = video.put(2, chunks[1].read_bytes())
    checks.check((code, body) == (200, {"received": 3}), f"the video goes on with the next chunk: {code} {body}")

    other = AudioUploader(audio.url.replace(f"/{session_id}/", "/nosuchid/"), audio.path)
    code, body = other.put(0, b"\xff")
    checks.check(code == 404, f"an upload to an unknown session is refused: {code} {body}")
    stop(client, session_id, checks)
    markers = [session_dir / "audio" / "audio.pcm.done", session_dir / "video" / "video.ts.done"]
    wait_for_files(markers, 10)
    audio_status, video_status = (read_json(marker) for marker in markers)
    checks.check(audio_status == {"status": "failed"},
                 f"the audio, which wasn't AAC (filler bytes), is marked failed: {audio_status}")
    checks.check(video_status == {"status": "ok"}, f"video.ts is marked complete: {video_status}")
    code, body = audio.put(150, b"\xff")
    checks.check(code == 410 and body.get("received") == 150, f"an audio upload after the end is gone: {code} {body}")
    code, body = video.put(3, chunks[2].read_bytes())
    checks.check(code == 410 and body.get("received") == 3, f"and a video chunk: {code} {body}")
    count, _ = frames(session_dir / "video" / "video.ts")
    expected = frames(chunks[0])[0] + frames(chunks[1])[0]
    checks.check(count == expected, f"video.ts holds the two readable chunks' {expected} frames ({count})")


def check_replacing(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    log.info("--- replacing")
    first_id, first_dir, _ = start(client, args, checks)
    second_id, second_dir, _ = start(client, args, checks)  # without stopping the first
    checks.check(second_id != first_id, "starting a session while one is active starts a new one")
    log.info("the first session, %s, should be ended:", first_id)
    check_marked(first_dir, checks)
    status, body = client.stop_session(first_id)
    checks.check(status == 409, f"and stopping it is refused, since it isn't active: {status} {body}")
    stop(client, second_id, checks)
    check_marked(second_dir, checks)
    log.info("--- no session")
    status, body = client.stop_session(second_id)
    checks.check(status == 409, f"stopping a session once none is active is refused: {status} {body}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="server address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="server port (default: 8000)")
    parser.add_argument("--sessions-dir", type=Path, default=Path("/sessions"),
                        help="the server's sessions folder, as seen here (default: /sessions)")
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
    if args.seconds < 3 * args.chunk_seconds:
        parser.error("--seconds must be at least three --chunk-seconds")
    testlog.setup("server", args.test_log_dir)
    for path in (args.audio_file, args.video_file):
        if not path.is_file():
            fail(f"no such file: {path}")
    if not args.sessions_dir.is_dir():
        fail(f"no such folder: {args.sessions_dir}")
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
        check_protocol(args, client, checks)
        check_recording(args, client, checks)
        check_uploads(args, client, checks)
        check_replacing(args, client, checks)
    finally:
        work_dir.cleanup()

    if checks.failed:
        fail(f"{checks.failed} check(s) failed")
    log.info("all checks passed")


if __name__ == "__main__":
    main()

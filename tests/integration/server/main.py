"""Integration test for the server, on its own: drives its HTTP API as the phone app does,
uploads audio and video to it as the app records them, and checks what it made of them against
the ground truth.

Needs only the server running: no GPU and no model services.

    docker compose up -d server
    docker compose run --rm server_test

Run it only while no real session is in progress: starting a session ends the one that is
active. Sessions made by the server name every model service in session.json, so any model
service that is running works on the test's sessions too (minutes of media each, with the full
inputs). The session directories are left in place for inspection; their ids are in the log.

The inputs (inputs/, kept out of git) are media already encoded as the app encodes it: AAC
audio (inputs/audio.aac, 16 kHz mono AAC-LC in ADTS) and H.264 video with a keyframe every
--chunk-seconds (inputs/video.mp4), at least two chunks long. The test replays them without
re-encoding (client.py, audio_copy_cmd and video_copy_cmd), in real time, so what it uploads is
the inputs themselves: it takes as long as the longer of the two.

The ground truth (ground_truth/, kept out of git) is what the server should make of them. Its
files were made with the server's own ffmpeg commands (server/converters.py, AudioDecoder; and
common/io.py, pcm_to_mp3 and ts_to_mp4; keep them the same), run in the tests image: it installs
the same ffmpeg as the server's image, and the same command gives the same bytes. To make the
inputs and the ground truth from any audio and video:

    ffmpeg -i <audio> -vn -ac 1 -ar 16000 -c:a aac -b:a 96k -f adts inputs/audio.aac
    cp inputs/audio.aac ground_truth/audio.aac
    ffmpeg -loglevel error -f aac -i pipe:0 -vn -f s16le -ac 1 -ar 16000 -flush_packets 1 pipe:1 \
        < inputs/audio.aac > ground_truth/audio.pcm
    ffmpeg -f s16le -ac 1 -ar 16000 -i ground_truth/audio.pcm ground_truth/audio.mp3
    ffmpeg -i <video> -map 0:v:0 -c:v libx264 -preset veryfast -tune zerolatency \
        -pix_fmt yuv420p -bf 0 -force_key_frames 'expr:gte(t,n_forced*2)' -sc_threshold 0 \
        -f mpegts ground_truth/video.ts
    ffmpeg -i ground_truth/video.ts -map 0:v:0 -c:v copy ground_truth/video.mp4
    cp ground_truth/video.mp4 inputs/video.mp4

The test refuses to start if inputs/audio.aac or inputs/video.mp4 isn't the ground truth's copy,
so ground truth made for other inputs can't be used by mistake.

It checks only what needs the deployed server: its configuration, the sessions volume the
services share, and its own ffmpeg, fed media as the app records it. The API's replies, the
upload stores and converters and the session manager are unit tested (tests/unit/server/),
and not again here. Checks, in order:

    recording   POST /sessions replies with upload URLs at the address the client reached
                and names the services the server is configured with, and session.json on
                the sessions volume does too. After replaying the inputs live (the audio
                uploaded every --upload-interval seconds, the video in MP4 chunks of
                --chunk-seconds, each uploaded once finished), then stopping the session once
                all of it is uploaded: by the stop's reply, the server holds all of both, and
                both recordings are marked complete {"status": "ok"}; then, against the
                ground truth:
                  audio/audio.aac   is ground_truth/audio.aac, byte for byte
                  audio/audio.pcm   is ground_truth/audio.pcm, byte for byte (the server
                                    decoded the audio piece by piece, as it was uploaded)
                  video/video.ts    decodes to ground_truth/video.ts's frames, every one, in
                                    order (its bytes differ: the server remuxed each chunk to
                                    MPEG-TS on its own, with its own timestamps)
                  audio/audio.mp3   (exported after the stop) is ground_truth/audio.mp3, byte
                                    for byte
                  video/video.mp4   (exported after the stop) decodes to ground_truth/video.mp4's
                                    frames, every one, in order: remuxed, not re-encoded (its
                                    bytes differ, as video.ts's do)
    unreadable  what the server's converters make of uploads they can't read: audio that
                isn't AAC is marked failed, and an MP4 chunk that can't be read is set aside
                in video/rejected/, the video going on with the chunks around it

With --restart-after <s>, the recording also tests the server carrying on with a session after a
crash: that many seconds into the recording, the test kills the server's container (SIGKILL) and
starts it again, the recording and its uploads going on meanwhile (they retry until it is back).
The server must say it carried on with the session (its log), and every check after the stop is
the same, byte for byte and frame for frame: nothing lost, nothing twice.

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
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, Union, cast

HERE = Path(__file__).resolve().parent
INTEGRATION = HERE.parent
sys.path.insert(0, str(INTEGRATION))
sys.path.insert(0, str(HERE))  # client.py
import testlog  # noqa: E402
from docker_api import DEFAULT_SOCKET, Docker, DockerError  # noqa: E402
from harness import Checks  # noqa: E402
from testlog import fail, log  # noqa: E402
from client import AudioUploader, ServerClient, VideoUploader, audio_copy_cmd, request, video_copy_cmd  # noqa: E402

# The media the test uploads, encoded as the app encodes it, and what the server should make of
# it (see the module's docstring). Kept out of git (tests/.gitignore): make them, or copy them
# in, on a new machine.
AUDIO = HERE / "inputs" / "audio.aac"
VIDEO = HERE / "inputs" / "video.mp4"
GROUND_TRUTH = HERE / "ground_truth"
EXPECTED = ("audio.aac", "audio.pcm", "audio.mp3", "video.ts", "video.mp4")
SERVICES = ("asr_service", "llm_extraction_service", "video_service")
SAMPLING_RATE = 16000  # the server's default SAMPLING_RATE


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


def decoded_frames(ffmpeg: str, path: Path) -> Optional[list[str]]:
    """The MD5 of each frame of `path`'s first video stream, decoded, in order (ffmpeg's framemd5);
    None if it can't be decoded. The same frames give the same list in any container."""
    result = subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        log.error("decoding %s failed: %s", path.name, result.stderr.strip()[-300:])
        return None
    return [line.rsplit(",", 1)[-1].strip() for line in result.stdout.splitlines()
            if line and not line.startswith("#")]


def named(path: Path) -> str:
    """`path` as the log names it: its directory and its name (audio/audio.pcm)."""
    return f"{path.parent.name}/{path.name}"


def check_frames(ffmpeg: str, path: Path, truth: Path, checks: Checks) -> None:
    """`path` decodes to the ground truth's frames (`truth`'s), every one, in order. Only the
    frames are compared: the server builds its containers chunk by chunk, with timestamps of its
    own, so their bytes differ from the ground truth's."""
    expected = decoded_frames(ffmpeg, truth)
    got = decoded_frames(ffmpeg, path) if path.is_file() else None
    if expected is None or got is None:
        checks.check(False, f"{named(path)} can't be compared with {named(truth)}: "
                            f"{named(truth) if expected is None else named(path)} couldn't be decoded")
        return
    at = next((i for i, (a, b) in enumerate(zip(expected, got)) if a != b), None)
    if at is None and len(got) != len(expected):
        at = min(len(got), len(expected))
    checks.check(at is None,
                 f"{named(path)} decodes to {named(truth)}'s {len(expected)} frames, in order" if at is None else
                 f"{named(path)} differs from {named(truth)} from frame {at}: "
                 f"{len(got)} frames, expected {len(expected)}")


def first_difference(a: bytes, b: bytes) -> Optional[int]:
    """Where `a` and `b` first differ (the shorter one's length if it is the start of the
    other); None if they are the same."""
    if a == b:
        return None
    shorter = min(len(a), len(b))
    return next((i for i in range(shorter) if a[i] != b[i]), shorter)


def check_bytes(path: Path, truth: Path, checks: Checks, bytes_per_second: Optional[int] = None) -> None:
    """`path` is the ground truth's `truth`, byte for byte. bytes_per_second (of raw audio) says
    how far in a difference is."""
    if not path.is_file():
        checks.check(False, f"{named(path)} is missing")
        return
    got, expected = path.read_bytes(), truth.read_bytes()
    at = first_difference(expected, got)
    where = f" ({at / bytes_per_second:.3f}s in)" if at is not None and bytes_per_second else ""
    checks.check(at is None, f"{named(path)} is {named(truth)}, byte for byte ({len(got)} bytes)" if at is None else
                 f"{named(path)} differs from {named(truth)} from byte {at}{where}: "
                 f"{len(got)} bytes, expected {len(expected)}")


def record(args: argparse.Namespace, cmd: list[str], what: str) -> subprocess.Popen[bytes]:
    log.info("recording %s: %s", what, shlex.join(cmd))
    return subprocess.Popen(cmd, stderr=testlog.stream())


def record_audio(args: argparse.Namespace, out: Path, realtime: bool = True) -> subprocess.Popen[bytes]:
    """Starts replaying the input audio to `out` as the app records (AAC, ADTS, growing)."""
    return record(args, audio_copy_cmd(args.ffmpeg, args.audio_file, out, realtime), "audio")


def record_video(args: argparse.Namespace, out_dir: Path, realtime: bool = True) -> subprocess.Popen[bytes]:
    """Starts replaying the input video to MP4 chunks in out_dir, as the app records."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return record(args, video_copy_cmd(args.ffmpeg, args.video_file, out_dir, args.chunk_seconds, realtime), "video")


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


def wait_for_files(paths: list[Path], timeout: float, since: float) -> float:
    """Waits until every path exists, up to `timeout` seconds after `since` (time.monotonic());
    returns how long after `since` they were all there (by when it looked), or -1 on timeout."""
    while not all(p.exists() for p in paths):
        if time.monotonic() - since > timeout:
            return -1
        time.sleep(0.1)
    return time.monotonic() - since


def check_marked(session_dir: Path, checks: Checks) -> None:
    """Both recordings are marked complete {"status": "ok"}, already: the server writes the
    markers once its converters have finished each recording, before it replies to the stop.
    "ok" means the server's ffmpeg converted the real media."""
    markers = [session_dir / f"{name}.done" for name in ("audio/audio.pcm", "video/video.ts")]
    for marker in markers:
        status = read_json(marker)
        checks.check(status == {"status": "ok"}, f"{marker.name[:-5]} is marked complete: {status}")


def restart_server(args: argparse.Namespace, recording: Callable[[], bool], result: list[tuple[bool, str]]) -> None:
    """--restart-after: kills the server's container as a crash would (SIGKILL) that many seconds
    into the recording, and starts it again, the recording and its uploads going on meanwhile
    (the uploaders retry until it is back). Puts (ok, message) in `result`."""
    time.sleep(args.restart_after)
    if not recording():
        result.append((False, f"the recording had ended before the server was to be killed: use a smaller "
                              f"--restart-after than {args.restart_after:g}"))
        return
    log.info("killing the server (container %s), then starting it again", args.server_container[:12])
    try:
        Docker(args.docker_socket).kill_and_start(args.server_container)
    except DockerError as exc:
        result.append((False, f"couldn't restart the server: {exc}"))
        return
    log.info("the server is running again")
    result.append((True, f"the server was killed {args.restart_after:g}s into the recording and started again"))


def check_resumed(args: argparse.Namespace, session_id: str, checks: Checks) -> None:
    """The server, started again, carried on with the session (server/sessions.py, its log is
    written anew at each start)."""
    try:
        text = args.server_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    line = next((line for line in text.splitlines()
                 if f"session {session_id} was being recorded when the server stopped" in line), None)
    checks.check(line is not None, f"the server carried on with the session: {line.split(' WARNING ')[-1]}"
                 if line else f"the server's log ({args.server_log}) doesn't say it carried on with the session")


def check_recording(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    log.info("--- recording checks")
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
    restarted: list[tuple[bool, str]] = []
    if args.restart_after is not None:
        threads.append(threading.Thread(target=restart_server, daemon=True,
                                        args=(args, lambda: audio_recorder.poll() is None, restarted)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if args.restart_after is not None:
        if checks.check(*(restarted[0] if restarted else (False, "the server wasn't restarted"))):
            check_resumed(args, session_id, checks)
    checks.check(not errors and audio_recorder.returncode == video_recorder.returncode == 0,
                 f"the recordings and their uploads ran to the end {errors or ''}")

    size, chunks = aac.stat().st_size, video.finished()
    reply = stop(client, session_id, checks)
    stopped = time.monotonic()
    checks.check(reply.get("audio_received") == size and reply.get("video_received") == len(chunks),
                 f"the stop says the server holds all {size} bytes of audio and {len(chunks)} video chunks: {reply}")

    check_marked(session_dir, checks)
    truth, audio_dir, video_dir = args.ground_truth, session_dir / "audio", session_dir / "video"
    check_bytes(audio_dir / "audio.aac", truth / "audio.aac", checks)
    check_bytes(audio_dir / "audio.pcm", truth / "audio.pcm", checks, bytes_per_second=2 * SAMPLING_RATE)
    check_frames(args.ffmpeg, video_dir / "video.ts", truth / "video.ts", checks)

    waited = wait_for_files([audio_dir / "audio.mp3", video_dir / "video.mp4"], args.timeout, stopped)
    checks.check(waited >= 0, f"the recordings were exported in the background, by {waited:.1f}s after the stop's reply"
                 if waited >= 0 else f"the recordings weren't exported within {args.timeout:g}s")
    check_bytes(audio_dir / "audio.mp3", truth / "audio.mp3", checks)
    check_frames(args.ffmpeg, video_dir / "video.mp4", truth / "video.mp4", checks)


def check_unreadable(args: argparse.Namespace, client: ServerClient, checks: Checks) -> None:
    """What the server's own converters (its ffmpeg) make of uploads they can't read: audio that
    isn't AAC, and an MP4 chunk that isn't one, between two real chunks. How the upload
    protocol refuses requests is unit tested (tests/unit/server/test_api.py)."""
    log.info("--- unreadable checks")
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
    parser.add_argument("--audio-file", type=Path, default=AUDIO,
                        help=f"AAC (ADTS) to upload, as the app records (default: {AUDIO})")
    parser.add_argument("--video-file", type=Path, default=VIDEO,
                        help=f"H.264 video to upload in chunks, with a keyframe every --chunk-seconds (default: {VIDEO})")
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH,
                        help=f"what the server should make of the inputs: {', '.join(EXPECTED)} "
                             f"(default: {GROUND_TRUTH})")
    parser.add_argument("--upload-interval", type=float, default=2.0,
                        help="seconds between uploads while recording (default: 2)")
    parser.add_argument("--chunk-seconds", type=float, default=2.0,
                        help="seconds of video in each MP4 chunk: the input's keyframe interval (default: 2)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds to wait for a reply, and for the exports (default: 60)")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg binary to record with (default: ffmpeg)")
    parser.add_argument("--restart-after", type=float, metavar="SECONDS",
                        help="test the server carrying on with a session after a crash: kill its container "
                             "(SIGKILL) this many seconds into the recording and start it again; the checks "
                             "after the stop are the same. Needs the Docker socket (docker-compose.yml)")
    parser.add_argument("--docker-socket", default=DEFAULT_SOCKET,
                        help=f"the Docker socket, for --restart-after (default: {DEFAULT_SOCKET})")
    parser.add_argument("--server-log", type=Path, default=Path("/logs/server.log"),
                        help="the server's log, for --restart-after (default: /logs/server.log)")
    testlog.add_args(parser)
    args = parser.parse_args()
    testlog.setup("server", args.test_log_dir)
    for path, codec in ((args.audio_file, "aac"), (args.video_file, "h264")):
        if not path.is_file():
            fail(f"no such file: {path} (see this test's docstring to make it)")
        duration, found = probe(path)
        if found != codec:
            fail(f"{path} is {found}, not {codec}: the inputs are media already encoded as the app does")
        if path == args.video_file and (duration or 0) < 2 * args.chunk_seconds:
            fail(f"{path} is {duration}s long: check_unreadable needs two chunks of --chunk-seconds")
    for name in EXPECTED:
        if not (args.ground_truth / name).is_file():
            fail(f"no such file: {args.ground_truth / name} (see this test's docstring to make it)")
    for path, name in ((args.audio_file, "audio.aac"), (args.video_file, "video.mp4")):
        if path.read_bytes() != (args.ground_truth / name).read_bytes():
            fail(f"{path} isn't {args.ground_truth / name}: the ground truth is for other inputs")
    if not args.sessions_dir.is_dir():
        fail(f"no such directory: {args.sessions_dir}")
    if args.restart_after is not None:
        try:
            args.server_container = Docker(args.docker_socket).compose_container("server")
        except DockerError as exc:
            fail(f"--restart-after needs the server's container, through the Docker socket: {exc}")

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

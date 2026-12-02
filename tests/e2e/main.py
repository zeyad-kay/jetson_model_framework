"""Mock client that streams test media to the server, like the phone app would.

It starts a session over the server's HTTP API, then, in real time, as the app does: records the
test audio (tests/integration/asr/inputs/audio.mp3) to a growing AAC file and the test video
(video/inputs/video.mp4) to MP4 chunks of --chunk-seconds, and uploads what is new every
--upload-interval seconds to the URLs the server returned. Then it stops the session,
once all of it is uploaded.

Modes:
    audio   only the .mp3
    video   only the .mp4 (its own audio track, if any, is dropped)
    both    the .mp4's video and the .mp3's audio together (default)

    python tests/e2e/main.py --host 192.168.4.1 --mode audio
    python tests/e2e/main.py --host 192.168.4.1 --mode both --audio-file clip.mp3 --video-file clip.mp4
    python tests/e2e/main.py --mode video --dry-run      # print the ffmpeg commands only

Ctrl-C stops recording early; what was recorded is still uploaded and the session is stopped
cleanly. Needs an ffmpeg with the mp3/h264 decoders and the aac and libx264 encoders (a stock
distro ffmpeg has them); pass another binary with --ffmpeg.
Only the standard library is used, so it runs on any machine that can reach the
server. Output, ffmpeg's included, goes to a log file in logs/tests (see
tests/integration/testlog.py; --test-log-dir to change it), not the console.

On the Jetson, whose own ffmpeg can't do this, run it in its container
(tests/Dockerfile), which reaches the server on the host network:

    docker compose run --rm e2e_test --mode audio
"""

import argparse
import shlex
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

# The test media, and testlog.py, are shared with the integration tests, and the client
# (client.py) with the server's.
INTEGRATION = Path(__file__).resolve().parent.parent / "integration"
sys.path.insert(0, str(INTEGRATION))
sys.path.insert(0, str(INTEGRATION / "server"))
import testlog  # noqa: E402
from testlog import fail, log  # noqa: E402
from client import (AudioUploader, ServerClient, UploadError, VideoUploader, audio_record_cmd,  # noqa: E402
                    video_record_cmd)

AUDIO = INTEGRATION / "asr" / "inputs" / "audio.mp3"
VIDEO = INTEGRATION / "video" / "inputs" / "video.mp4"
MODES = ("audio", "video", "both")


def stop_process(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default="both", help="what to stream (default: both)")
    parser.add_argument("--host", default="127.0.0.1", help="server address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="server port (default: 8000)")
    parser.add_argument("--audio-file", type=Path, default=AUDIO, help=f"audio source (default: {AUDIO})")
    parser.add_argument("--video-file", type=Path, default=VIDEO, help=f"video source (default: {VIDEO})")
    parser.add_argument("--upload-interval", type=float, default=5.0,
                        help="seconds between uploads, like the app's (default: 5)")
    parser.add_argument("--chunk-seconds", type=float, default=5.0,
                        help="seconds of video in each MP4 chunk (default: 5)")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg binary to record with (default: ffmpeg)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the ffmpeg commands without contacting the server")
    testlog.add_args(parser)
    args = parser.parse_args()
    if not args.dry_run:
        testlog.setup("e2e", args.test_log_dir)

    audio = args.audio_file if args.mode in ("audio", "both") else None
    video = args.video_file if args.mode in ("video", "both") else None
    for path in (audio, video):
        if path is not None and not path.is_file():
            fail(f"no such file: {path}")

    if args.dry_run:
        if audio:
            print(shlex.join(audio_record_cmd(args.ffmpeg, audio, Path("<recording>.aac"))))
        if video:
            print(shlex.join(video_record_cmd(args.ffmpeg, video, Path("<chunks>"), chunk_seconds=args.chunk_seconds)))
        return
    work_dir = tempfile.TemporaryDirectory(prefix="e2e-")  # the recordings, as the app keeps them
    recordings = Path(work_dir.name)

    server = ServerClient(f"http://{args.host}:{args.port}")
    try:
        status, session = server.start_session()
    except OSError as exc:
        fail(f"could not reach the server at {server.base_url}: {exc}")
    if status != 201:
        fail(f"could not start a session: {status} {session.get('error')}")
    down = [name for name, ok in (session.get("services") or {}).items() if not ok]
    if down:
        log.warning("these services are down (they pick the session up once they are back): %s", ", ".join(down))

    running, failures = [], []
    stop_waiting = threading.Event()
    try:
        streams = []  # (recorder command, uploader) for each of audio and video
        if audio:
            streams.append((audio_record_cmd(args.ffmpeg, audio, recordings / "audio.aac"),
                            AudioUploader(session["audio_upload_url"], recordings / "audio.aac",
                                          max_bytes=session["max_audio_bytes"])))
        if video:
            (recordings / "video").mkdir()
            streams.append((video_record_cmd(args.ffmpeg, video, recordings / "video",
                                             chunk_seconds=args.chunk_seconds),
                            VideoUploader(session["video_upload_url"], recordings / "video")))
        for cmd, uploader in streams:
            log.info("recording, and uploading every %gs to %s", args.upload_interval, uploader.url)
            log.info("  %s", shlex.join(cmd))
            recorder = subprocess.Popen(cmd, stderr=testlog.stream())

            def upload(uploader=uploader, recorder=recorder) -> None:
                try:
                    uploader.follow(lambda: recorder.poll() is None, args.upload_interval, stop_waiting)
                except (UploadError, OSError) as exc:
                    failures.append(f"uploading to {uploader.url} failed: {exc}")
                    log.error("uploading to %s failed: %s", uploader.url, exc)

            thread = threading.Thread(target=upload, daemon=True)
            thread.start()
            running.append((recorder, thread))
        for recorder, thread in running:
            recorder.wait()
            if recorder.returncode != 0:
                failures.append(f"a recorder exited with code {recorder.returncode}")
            thread.join()
        log.info("streaming finished, stopping the session")
    except KeyboardInterrupt:
        log.warning("interrupted, stopping")
        for recorder, _ in running:
            stop_process(recorder)
        stop_waiting.set()
        for _, thread in running:
            thread.join()  # uploads the rest of what was recorded
    except FileNotFoundError:
        failures.append(f"ffmpeg not found: {args.ffmpeg}")
    finally:
        # Everything recorded is uploaded by now (the upload threads upload the rest before they
        # end), unless an upload failed.
        status, stopped = server.stop_session(session["session_id"])
        work_dir.cleanup()

    if status != 200:
        fail(f"could not stop the session: {status} {stopped.get('error')}")
    if failures:
        fail(f"session {session['session_id']} done, but: {'; '.join(failures)}")
    log.info("session %s done", session["session_id"])


if __name__ == "__main__":
    main()

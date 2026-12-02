"""The converters (server/converters.py): AudioDecoder decodes audio.aac to audio.pcm as it grows,
with one ffmpeg; VideoRemuxer remuxes each chunk onto video.ts, its timestamps carrying on, and
sets aside a chunk it can't read. A converter that fails stops, and its store goes on storing.

Most tests use `cat` as the audio decoder, so audio.pcm must end up equal to the uploaded bytes,
and a fake remux that copies the chunk (upload_helpers.py). The two with real ffmpeg skip where
it can't encode AAC / H.264 or write raw PCM (the host's minimal build); run them in the tests
image, whose ffmpeg is the server's (Ubuntu's):

    docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \\
        -m pytest -p no:cacheprovider tests/unit/server/test_converters.py
"""

import subprocess
from pathlib import Path

import pytest

from conftest import wait_until
from server.converters import AudioDecoder
from upload_helpers import fake_remux, make_audio, make_video, put


def test_the_decoder_gets_the_bytes_as_they_come(tmp_path: Path) -> None:
    store, decoder = make_audio(tmp_path)
    put(store, 0, b"x" * 1000)
    assert wait_until(lambda: decoder.output_path.exists() and decoder.output_path.stat().st_size == 1000)
    put(store, 1000, b"y" * 500)
    assert wait_until(lambda: decoder.output_path.stat().st_size == 1500)
    assert decoder.finish() == "ok"


def test_no_decoder_runs_for_a_session_without_audio(tmp_path: Path) -> None:
    store, decoder = make_audio(tmp_path, decoder=("sh", "-c", "exit 1"))  # would fail if it ran
    assert decoder.finish() == "ok"
    assert not decoder.output_path.exists()


def test_a_failing_decoder_fails_the_audio_but_the_uploads_are_still_kept(tmp_path: Path) -> None:
    store, decoder = make_audio(tmp_path, decoder=("sh", "-c", "exit 3"))
    put(store, 0, b"ab")
    put(store, 2, b"cd")
    assert decoder.finish() == "failed"
    assert store.raw_path.read_bytes() == b"abcd"


def test_a_converter_that_failed_before_the_stop_still_reports_it_and_the_store_goes_on(tmp_path: Path) -> None:
    store, decoder = make_audio(tmp_path)

    def broken(seen: int, stored: int) -> None:
        raise RuntimeError("can't convert")

    decoder._commit_chunks_to_full_track = broken  # type: ignore[method-assign]
    put(store, 0, b"ab")
    assert wait_until(lambda: decoder.status == "failed")  # ended on its own, before the stop
    assert put(store, 2, b"cd") == 4  # still stored, to be converted again later
    assert decoder.finish() == "failed"  # the stop is still told, so the done marker says so
    assert store.raw_path.read_bytes() == b"abcd"


def test_the_real_decoder_turns_aac_uploaded_in_arbitrary_pieces_into_the_same_pcm(tmp_path: Path) -> None:
    aac = tmp_path / "source.aac"
    made = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                           "-ac", "1", "-ar", "48000", "-c:a", "aac", "-b:a", "48k", "-f", "adts", str(aac)],
                          capture_output=True)
    whole = subprocess.run(AudioDecoder.decoder_cmd(16000), input=aac.read_bytes() if made.returncode == 0 else b"",
                           capture_output=True)
    if made.returncode != 0 or whole.returncode != 0 or not whole.stdout:
        pytest.skip("this ffmpeg can't encode AAC or write raw PCM")
    data = aac.read_bytes()
    store, decoder = make_audio(tmp_path, decoder=None)
    offset = 0
    for size in (7, 1000, 333, 4096, 1):  # not on frame boundaries
        put(store, offset, data[offset:offset + size])
        offset += size
    put(store, offset, data[offset:])
    assert decoder.finish() == "ok"
    assert decoder.output_path.read_bytes() == whole.stdout
    assert abs(len(whole.stdout) / 32000 - 3.0) < 0.1


def test_an_unreadable_chunk_is_skipped_and_kept_aside(tmp_path: Path) -> None:
    calls: list[tuple[bytes, float]] = []
    store, remuxer = make_video(tmp_path, fake_remux(calls))
    put(store, 0, b"zero")
    assert put(store, 1, b"bad") == 2  # counted, so the client goes on with the next
    assert put(store, 2, b"two") == 3
    assert remuxer.finish() == "ok"
    assert (remuxer.directory / "rejected" / "000001.mp4").read_bytes() == b"bad"
    assert remuxer.output_path.read_bytes() == b"zerotwo"
    assert calls[-1] == (b"two", 1.0)  # the skipped chunk adds no time


def test_a_video_that_cant_be_written_fails_but_its_chunks_are_still_kept(tmp_path: Path) -> None:
    store, remuxer = make_video(tmp_path)
    remuxer.output_path.mkdir()  # can't be opened as a file
    assert put(store, 0, b"zero") == 1
    assert put(store, 1, b"one") == 2  # still stored
    assert remuxer.finish() == "failed"
    assert store.chunk_path(0).read_bytes() == b"zero" and store.chunk_path(1).read_bytes() == b"one"


def test_the_real_remux_joins_mp4_chunks_into_one_continuous_stream(tmp_path: Path) -> None:
    chunks = []
    for i in range(3):
        chunk = tmp_path / f"in{i}.mp4"
        made = None
        for encoder in ("libx264", "libx264rgb"):  # the video service's image has only the second
            made = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                                   "testsrc=size=160x120:rate=25:duration=2", "-c:v", encoder, "-g", "25", "-bf", "0",
                                   str(chunk)], capture_output=True)
            if made.returncode == 0:
                break
        if made is None or made.returncode != 0:
            pytest.skip("this ffmpeg can't encode H.264")
        chunks.append(chunk.read_bytes())
    store, remuxer = make_video(tmp_path, real=True)
    for i, data in enumerate(chunks):
        put(store, i, data)
    assert remuxer.finish() == "ok"
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                            "-of", "csv=p=0", str(remuxer.output_path)], capture_output=True, text=True)
    pts = [float(line.strip(",")) for line in probe.stdout.split()]
    assert len(pts) == 150  # 3 chunks of 2 s at 25 fps
    steps = sorted(b - a for a, b in zip(sorted(pts), sorted(pts)[1:]))
    assert abs(steps[0] - 0.04) < 0.002 and abs(steps[-1] - 0.04) < 0.002  # no gap, no overlap

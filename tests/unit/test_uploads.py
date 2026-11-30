"""The uploads (server/uploads.py): AudioUpload stores the bytes the client uploads, at their
offset, and feeds them to the decoder; VideoUpload remuxes the numbered MP4 chunks and appends
them to video.ts. Their HTTP side is tested in test_api.py.

Most tests use `cat` as the audio decoder, so audio.pcm must end up equal to the uploaded bytes,
and a fake remux that copies the chunk. The two with real ffmpeg skip where it can't encode
AAC / H.264 or write raw PCM (the host's minimal build); run them in the video service's image:

    docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 \\
        jetson_model_framework-video_service -m pytest -p no:cacheprovider tests/unit/test_uploads.py
"""

import subprocess
from pathlib import Path

import pytest
from conftest import wait_until

from server import uploads
from server.uploads import AudioUpload, ChunkUnreadable, UploadClosed, UploadGap, VideoUpload, decoder_cmd, remux


def make_audio(tmp_path, decoder=("cat",)) -> AudioUpload:
    (tmp_path / "s1" / "audio").mkdir(parents=True, exist_ok=True)
    upload = AudioUpload(tmp_path / "s1" / "audio" / "audio.aac", tmp_path / "s1" / "audio" / "audio.pcm",
                         list(decoder))
    upload.start()
    return upload


def fake_remux(calls=None):
    """A remux that copies the chunk as it is and says it lasts 1 s; b"bad" can't be read."""
    def run(chunk: Path, offset: float, out: Path):
        data = chunk.read_bytes()
        if calls is not None:
            calls.append((data, offset))
        if data == b"bad":
            return None
        out.write_bytes(data)
        return 1.0
    return run


def make_video(tmp_path, remux=None) -> VideoUpload:
    (tmp_path / "s1" / "video").mkdir(parents=True, exist_ok=True)
    upload = VideoUpload(tmp_path / "s1" / "video" / "video.ts", remux or fake_remux())
    upload.start()
    return upload


def add(upload: VideoUpload, number: int, data: bytes) -> int:
    chunk = upload.incoming()
    chunk.write_bytes(data)
    return upload.add(number, chunk)


def finished(upload) -> list[str]:
    """Finishes the upload; returns the statuses on_done was called with."""
    statuses = []
    upload.finish(statuses.append)
    assert upload.join(5)
    return statuses


# --- AudioUpload --------------------------------------------------------------------------------

def test_bytes_are_appended_once_each_in_order(tmp_path):
    upload = make_audio(tmp_path)
    assert upload.append(0, b"abcd") == 4
    assert upload.append(0, b"abcd") == 4  # a retry after a lost reply: nothing new
    assert upload.append(2, b"cdef") == 6  # overlaps: only "ef" is new
    with pytest.raises(UploadGap) as gap:
        upload.append(8, b"ij")  # "gh" is missing
    assert gap.value.received == 6
    assert upload.append(6, b"gh") == 8
    assert upload.received == 8
    assert upload.aac_path.read_bytes() == b"abcdefgh"
    assert finished(upload) == ["ok"]
    assert upload.pcm_path.read_bytes() == b"abcdefgh"


def test_the_decoder_gets_the_bytes_as_they_come(tmp_path):
    upload = make_audio(tmp_path)
    upload.append(0, b"x" * 1000)
    assert wait_until(lambda: upload.pcm_path.exists() and upload.pcm_path.stat().st_size == 1000)
    upload.append(1000, b"y" * 500)
    assert wait_until(lambda: upload.pcm_path.stat().st_size == 1500)
    assert finished(upload) == ["ok"]


def test_finishing_ends_with_what_it_holds_and_takes_no_more(tmp_path):
    upload = make_audio(tmp_path)
    upload.append(0, b"ab")
    assert finished(upload) == ["ok"]
    with pytest.raises(UploadClosed) as closed:
        upload.append(2, b"c")
    assert closed.value.received == 2
    assert upload.pcm_path.read_bytes() == b"ab"
    upload.finish(lambda status: pytest.fail("on_done called twice"))  # twice is a no-op


def test_no_decoder_runs_for_a_session_without_audio(tmp_path):
    upload = make_audio(tmp_path, decoder=("sh", "-c", "exit 1"))  # would fail if it ran
    assert finished(upload) == ["ok"]
    assert not upload.pcm_path.exists()


def test_a_failing_decoder_fails_the_audio_but_the_uploads_are_still_kept(tmp_path):
    upload = make_audio(tmp_path, decoder=("sh", "-c", "exit 3"))
    upload.append(0, b"ab")
    upload.append(2, b"cd")
    assert finished(upload) == ["failed"]
    assert upload.aac_path.read_bytes() == b"abcd"


def test_a_failed_write_keeps_nothing_of_the_upload(tmp_path, monkeypatch):
    upload = make_audio(tmp_path)
    upload.append(0, b"ab")

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(uploads.os, "fsync", full)
    with pytest.raises(OSError):
        upload.append(2, b"cd")
    assert upload.received == 2 and upload.aac_path.read_bytes() == b"ab"
    monkeypatch.undo()
    assert upload.append(2, b"cd") == 4  # the retry goes in where the failed one would have
    assert finished(upload) == ["ok"]
    assert upload.aac_path.read_bytes() == b"abcd"


def test_the_real_decoder_turns_aac_uploaded_in_arbitrary_pieces_into_the_same_pcm(tmp_path):
    aac = tmp_path / "source.aac"
    made = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                           "-ac", "1", "-ar", "48000", "-c:a", "aac", "-b:a", "48k", "-f", "adts", str(aac)],
                          capture_output=True)
    whole = subprocess.run(decoder_cmd(16000), input=aac.read_bytes() if made.returncode == 0 else b"",
                           capture_output=True)
    if made.returncode != 0 or whole.returncode != 0 or not whole.stdout:
        pytest.skip("this ffmpeg can't encode AAC or write raw PCM")
    data = aac.read_bytes()
    upload = make_audio(tmp_path)
    upload._decoder = decoder_cmd(16000)
    offset = 0
    for size in (7, 1000, 333, 4096, 1):  # not on frame boundaries
        upload.append(offset, data[offset:offset + size])
        offset += size
    upload.append(offset, data[offset:])
    assert finished(upload) == ["ok"]
    assert upload.pcm_path.read_bytes() == whole.stdout
    assert abs(len(whole.stdout) / 32000 - 3.0) < 0.1


# --- VideoUpload --------------------------------------------------------------------------------

def test_chunks_are_appended_once_each_in_order_with_their_timestamps_carrying_on(tmp_path):
    calls = []
    upload = make_video(tmp_path, fake_remux(calls))
    assert not upload.ts_path.exists()  # until the first chunk: the video service would time out on it
    assert add(upload, 0, b"zero") == 1
    assert add(upload, 0, b"zero") == 1  # a retry: skipped
    with pytest.raises(UploadGap) as gap:
        add(upload, 2, b"two")
    assert gap.value.received == 1
    assert add(upload, 1, b"one") == 2
    assert upload.ts_path.read_bytes() == b"zeroone"
    assert calls == [(b"zero", 0.0), (b"one", 1.0)]  # each starts where the one before ended
    assert not list(upload.ts_path.parent.glob(".chunk-*"))  # nothing left behind
    assert upload.wants(2) and not upload.wants(1)
    assert finished(upload) == ["ok"]
    with pytest.raises(UploadClosed):
        add(upload, 2, b"two")


def test_an_unreadable_chunk_is_skipped_and_kept_aside(tmp_path):
    calls = []
    upload = make_video(tmp_path, fake_remux(calls))
    add(upload, 0, b"zero")
    with pytest.raises(ChunkUnreadable) as unreadable:
        add(upload, 1, b"bad")
    assert unreadable.value.received == 2  # counted, so the client goes on with the next
    assert (upload.ts_path.parent / "rejected" / "000001.mp4").read_bytes() == b"bad"
    assert add(upload, 2, b"two") == 3
    assert upload.ts_path.read_bytes() == b"zerotwo"
    assert calls[-1] == (b"two", 1.0)  # the skipped chunk adds no time


def test_a_failed_chunk_write_keeps_nothing_of_it(tmp_path, monkeypatch):
    upload = make_video(tmp_path)
    add(upload, 0, b"zero")

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(uploads.os, "fsync", full)
    with pytest.raises(OSError):
        add(upload, 1, b"one")
    assert upload.received == 1 and upload.ts_path.read_bytes() == b"zero"
    monkeypatch.undo()
    assert add(upload, 1, b"one") == 2
    assert upload.ts_path.read_bytes() == b"zeroone"


def test_the_real_remux_joins_mp4_chunks_into_one_continuous_stream(tmp_path):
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
        if made.returncode != 0:
            pytest.skip("this ffmpeg can't encode H.264")
        chunks.append(chunk.read_bytes())
    upload = make_video(tmp_path, remux=remux)
    for i, data in enumerate(chunks):
        add(upload, i, data)
    assert finished(upload) == ["ok"]
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                            "-of", "csv=p=0", str(upload.ts_path)], capture_output=True, text=True)
    pts = [float(line.strip(",")) for line in probe.stdout.split()]
    assert len(pts) == 150  # 3 chunks of 2 s at 25 fps
    steps = sorted(b - a for a, b in zip(sorted(pts), sorted(pts)[1:]))
    assert abs(steps[0] - 0.04) < 0.002 and abs(steps[-1] - 0.04) < 0.002  # no gap, no overlap

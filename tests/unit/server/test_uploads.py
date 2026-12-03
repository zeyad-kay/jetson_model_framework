"""The upload stores (server/uploads.py): each takes the pieces of its stream only in order (a
retry, an overlap or a gap is refused), stores each durably or not at all, and takes no more
once closed. Their converters are tested in test_converters.py, their HTTP side in test_api.py."""

from pathlib import Path

import pytest

from conftest import wait_until
from server import uploads
from server.uploads import AudioUploadStore, UploadClosed, UploadOutOfOrder
from upload_helpers import fail_fsync, fake_remux, make_audio, make_video, put


def test_a_store_takes_uploads_only_once_opened(tmp_path: Path) -> None:
    store = AudioUploadStore(tmp_path / "audio.aac")
    with pytest.raises(UploadClosed):
        store.is_valid(0)
    store.open()
    assert store.is_valid(0)


def test_audio_is_stored_only_in_order(tmp_path: Path) -> None:
    store, decoder = make_audio(tmp_path)
    assert put(store, 0, b"abcd") == 4
    for position, data in [(0, b"abcd"),  # a retry after a lost reply
                           (2, b"cdef"),  # an overlap
                           (8, b"ij")]:  # a gap: "efgh" is missing
        assert not store.is_valid(position)
        with pytest.raises(UploadOutOfOrder) as refused:
            put(store, position, data)
        assert refused.value.received == 4
    assert store.is_valid(4)
    assert put(store, 4, b"efgh") == 8
    assert store.received() == 8
    assert store.raw_path.read_bytes() == b"abcdefgh"
    assert decoder.finish() == "ok"
    assert decoder.output_path.read_bytes() == b"abcdefgh"


def test_finishing_ends_with_what_it_holds_and_takes_no_more(tmp_path: Path) -> None:
    store, decoder = make_audio(tmp_path)
    put(store, 0, b"ab")
    assert decoder.finish() == "ok"
    with pytest.raises(UploadClosed) as closed:
        put(store, 2, b"c")
    assert closed.value.received == 2
    with pytest.raises(UploadClosed):
        store.is_valid(2)
    assert decoder.output_path.read_bytes() == b"ab"
    assert decoder.finish() == "ok"  # twice gives the same status


def test_a_failed_audio_write_keeps_nothing_of_the_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, decoder = make_audio(tmp_path)
    put(store, 0, b"ab")
    monkeypatch.setattr(uploads.os, "fsync", fail_fsync)
    with pytest.raises(OSError):
        put(store, 2, b"cd")
    assert store.received() == 2 and store.raw_path.read_bytes() == b"ab"
    monkeypatch.undo()
    assert put(store, 2, b"cd") == 4  # the retry goes in where the failed one would have
    assert decoder.finish() == "ok"
    assert store.raw_path.read_bytes() == b"abcd"


def test_chunks_are_stored_only_in_order_and_remuxed_with_their_timestamps_carrying_on(tmp_path: Path) -> None:
    calls: list[tuple[bytes, float]] = []
    store, remuxer = make_video(tmp_path, fake_remux(calls))
    assert not remuxer.output_path.exists()  # until the first chunk: the video service would time out on it
    assert put(store, 0, b"zero") == 1
    for number in (0, 2):  # a retry, a gap
        with pytest.raises(UploadOutOfOrder) as refused:
            put(store, number, b"other")
        assert refused.value.received == 1
    assert put(store, 1, b"one") == 2
    assert store.is_valid(2) and not store.is_valid(1)
    assert wait_until(lambda: remuxer.output_path.exists() and remuxer.output_path.read_bytes() == b"zeroone")
    assert remuxer.finish() == "ok"
    assert calls == [(b"zero", 0.0), (b"one", 1.0)]  # each starts where the one before ended
    assert not store.raw_path.exists()  # every chunk remuxed and deleted
    assert not list(remuxer.directory.glob(".*"))  # nothing left behind
    with pytest.raises(UploadClosed):
        put(store, 2, b"two")


def test_a_failed_chunk_store_keeps_nothing_of_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, remuxer = make_video(tmp_path)
    put(store, 0, b"zero")
    assert wait_until(lambda: not store.chunk_path(0).exists())  # remuxed
    monkeypatch.setattr(uploads.os, "fsync", fail_fsync)
    with pytest.raises(OSError):
        put(store, 1, b"one")
    assert store.received() == 1 and not store.chunk_path(1).exists()
    monkeypatch.undo()
    assert put(store, 1, b"one") == 2
    assert remuxer.finish() == "ok"
    assert remuxer.output_path.read_bytes() == b"zeroone"


def test_an_audio_store_opened_again_takes_up_where_the_file_ends(tmp_path: Path) -> None:
    (tmp_path / "audio.aac").write_bytes(b"abcdef")  # stored by a run of the server that died
    store = AudioUploadStore(tmp_path / "audio.aac")
    store.open()
    assert store.received() == 6
    assert not store.is_valid(0) and store.is_valid(6)
    assert put(store, 6, b"gh") == 8
    assert (tmp_path / "audio.aac").read_bytes() == b"abcdefgh"


def test_a_video_store_opened_again_counts_the_converted_chunks_and_those_still_stored(tmp_path: Path) -> None:
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    for number in (3, 4, 6):  # 0-2 converted and deleted; 6 isn't next to 4, so it can't be stored
        (chunks / f"{number:06d}.mp4").write_bytes(b"x")
    store = uploads.VideoUploadStore(chunks, converted=3)
    store.open()
    assert store.received() == 5 and store.is_valid(5)

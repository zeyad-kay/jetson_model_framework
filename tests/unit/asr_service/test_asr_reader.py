"""PcmReader (asr_service/reader.py): reading audio.pcm chunk by chunk as it grows, then the rest
once it is marked complete."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from asr_service.reader import PcmReader
from common.io import write_done


def pcm(*values: int) -> bytes:
    return np.array(values, dtype="<i2").tobytes()


def span(index: int) -> tuple[int, int]:
    """Chunks of 4 samples, every 3: they overlap by 1."""
    return 3 * index, 3 * index + 4


def read_chunk(reader: PcmReader) -> dict[str, Any]:
    """The reader's next chunk, which must be there."""
    inputs = reader.read()
    assert inputs is not None
    return inputs


def test_pcm_reader_hands_out_each_chunk_once_recorded_then_the_rest(tmp_path: Path) -> None:
    path = tmp_path / "audio.pcm"
    reader = PcmReader(path, span)
    assert reader.read() is None  # not created yet
    path.write_bytes(pcm(16384, -16384, 0) + b"\x01")  # and half of the next sample
    assert reader.read() is None  # not a chunk yet
    with path.open("ab") as f:
        f.write(b"\x00" + pcm(*range(5, 10)))  # completes the sample, then 5 more: 9
    first = read_chunk(reader)
    assert first["samples"].dtype == np.float32
    assert first["samples"].tolist() == [0.5, -0.5, 0.0, 1 / 32768] and first["final"] is False
    second = read_chunk(reader)
    assert (second["samples"] * 32768).tolist() == [1, 5, 6, 7] and second["final"] is False
    assert reader.read() is None  # samples 6 to 8 are fewer than a chunk
    write_done(path)
    last = read_chunk(reader)
    assert (last["samples"] * 32768).tolist() == [7, 8, 9] and last["final"] is True  # the rest
    with pytest.raises(EOFError):
        reader.read()
    reader.close()


def test_pcm_reader_ending_on_a_whole_chunk_still_hands_out_the_rest(tmp_path: Path) -> None:
    path = tmp_path / "audio.pcm"
    path.write_bytes(pcm(*range(1, 5)))
    write_done(path)
    reader = PcmReader(path, span)
    assert read_chunk(reader)["final"] is False
    last = read_chunk(reader)
    assert (last["samples"] * 32768).tolist() == [4] and last["final"] is True  # the overlap
    reader.close()


def test_pcm_reader_of_a_file_complete_without_audio_gives_one_final_read(tmp_path: Path) -> None:
    path = tmp_path / "audio.pcm"
    write_done(path)  # no stream was ever published
    reader = PcmReader(path, span)
    inputs = read_chunk(reader)
    assert inputs["final"] is True and len(inputs["samples"]) == 0
    with pytest.raises(EOFError):
        reader.read()
    reader.close()


def test_pcm_reader_with_start_reads_the_audio_from_that_sample(tmp_path: Path) -> None:
    path = tmp_path / "audio.pcm"
    path.write_bytes(pcm(*range(1, 11)))  # samples 1 to 10
    write_done(path)
    reader = PcmReader(path, span, start=3)  # the chunks are counted from the file's 4th sample
    first = read_chunk(reader)
    assert (first["samples"] * 32768).tolist() == [4, 5, 6, 7] and first["final"] is False
    last = read_chunk(reader)
    assert (last["samples"] * 32768).tolist() == [7, 8, 9, 10] and last["final"] is False
    final = read_chunk(reader)
    assert (final["samples"] * 32768).tolist() == [10] and final["final"] is True
    with pytest.raises(EOFError):
        reader.read()
    reader.close()

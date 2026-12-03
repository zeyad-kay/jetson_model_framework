"""SegmentReader (llm_extraction_service/reader.py): handing out each segment of segments.json
once, in order, as the ASR service rewrites it, until it is marked complete."""

from pathlib import Path

import pytest

from common.io import write_done
from conftest import make_session
from llm_extraction_helpers import write_segments
from llm_extraction_service.reader import SegmentReader


@pytest.fixture
def session(tmp_path: Path) -> Path:
    return make_session(tmp_path, "s1")


def next_id(reader: SegmentReader) -> int:
    """The segment_id of the reader's next segment, which must be there."""
    segment = reader.read()
    assert segment is not None
    return segment["segment_id"]


def test_segment_reader_hands_out_each_segment_once_in_order(session: Path) -> None:
    path = session / "transcript" / "segments.json"
    reader = SegmentReader(path)
    assert reader.read() is None  # no file yet
    path.write_text('[{"segment_id": 1')  # half-written: no segments yet
    assert reader.read() is None
    write_segments(session, [2, 1])
    assert [next_id(reader), next_id(reader), reader.read()] == [1, 2, None]
    write_segments(session, [1, 2])  # rewritten, nothing new
    assert reader.read() is None
    write_segments(session, [1, 2, 3, 4])
    assert [next_id(reader), next_id(reader), reader.read()] == [3, 4, None]


def test_segment_reader_hands_out_every_segment_before_eof(session: Path) -> None:
    path = session / "transcript" / "segments.json"
    reader = SegmentReader(path)
    write_segments(session, [1, 2])
    write_done(path)
    assert [next_id(reader), next_id(reader)] == [1, 2]
    with pytest.raises(EOFError):
        reader.read()


def test_segment_reader_ends_when_the_transcript_is_complete_without_segments(session: Path) -> None:
    path = session / "transcript" / "segments.json"
    reader = SegmentReader(path)
    assert reader.read() is None
    write_done(path, "failed")  # e.g. the ASR service failed before writing any
    with pytest.raises(EOFError):
        reader.read()


def test_segment_reader_after_a_segment_starts_with_the_next(session: Path) -> None:
    reader = SegmentReader(session / "transcript" / "segments.json", after=2)
    write_segments(session, [1, 2, 3])
    assert [next_id(reader), reader.read()] == [3, None]

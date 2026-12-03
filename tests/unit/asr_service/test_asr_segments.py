"""SpeakerSegmentTracker (asr_service/segments.py): placing words with their speakers once the
diarizer's turns reach them, and closing segments at speaker changes and pauses; both trackers
carrying on the segments an earlier run wrote."""

from pathlib import Path
from typing import Any

from asr_fakes import read, turn, word_speakers, words
from asr_service.segments import SegmentTracker, SpeakerSegmentTracker


def make_tracker(tmp_path: Path, min_pause: float = 20.0, min_length: float = 20.0) -> SpeakerSegmentTracker:
    return SpeakerSegmentTracker(tmp_path / "segments.json", min_pause, min_length, token_seconds=0.1, margin=0.2)


def test_speaker_tracker_closes_at_a_speaker_change_once_min_length_long(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path, min_length=0.5)
    for text, t in [(" Hel", 0.0), ("lo", 0.2), (" there.", 0.5), (" Hi", 2.0)]:
        tracker.add(text, t)
    tracker.tick(2.5)
    assert read(tracker.path) == []  # the diarizer hasn't reached them yet
    tracker.add_turns([turn(0.0, 1.5, 0), turn(1.5, 2.0, 1)])
    tracker.add_turns([turn(2.0, 3.0, 1)])
    tracker.tick(3.0)
    assert read(tracker.path) == [{
        "segment_id": 1, "start": 0.0, "end": 0.6,
        "text": [{"word": "Hello", "start": 0.0, "end": 0.3, "speaker": 0},
                 {"word": "there.", "start": 0.5, "end": 0.6, "speaker": 0}],
    }]
    tracker.close()
    segments = read(tracker.path)
    assert [(word_speakers(s), words(s)) for s in segments] == [([0, 0], "Hello there."), ([1], "Hi")]


def test_speaker_tracker_keeps_speakers_together_until_min_length(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path, min_length=20.0)
    for text, t in [(" Hello", 0.0), (" there.", 0.5), (" Hi.", 2.0), (" Pulse?", 4.0)]:
        tracker.add(text, t)
    tracker.add_turns([turn(0.0, 1.5, 0), turn(1.5, 3.5, 1), turn(3.5, 5.0, 0)])
    tracker.tick(5.0)
    assert len(tracker) == 0  # two speaker changes, but only 4.1 s of audio
    tracker.close()
    segments = read(tracker.path)
    assert [(word_speakers(s), words(s)) for s in segments] == [([0, 0, 1, 0], "Hello there. Hi. Pulse?")]


def test_speaker_tracker_ends_a_long_segment_with_the_turn_that_reaches_min_length(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path, min_length=1.0)
    for text, t in [(" One.", 0.0), (" Two.", 0.5), (" Three.", 1.5), (" Four.", 2.0), (" Five.", 3.0)]:
        tracker.add(text, t)
    tracker.add_turns([turn(0.0, 0.4, 0), turn(0.4, 2.9, 1), turn(2.9, 4.0, 0)])
    tracker.close()
    # 1 s is reached during speaker 1's turn ("Three." ends 1.6 s in): it closes once that turn is over
    segments = read(tracker.path)
    assert [(word_speakers(s), words(s)) for s in segments] == [
        ([0, 1, 1, 1], "One. Two. Three. Four."), ([0], "Five.")]


def test_speaker_tracker_does_not_split_one_speakers_long_turn(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path, min_length=1.0)
    for text, t in [(" One.", 0.0), (" Two.", 1.5), (" Three.", 3.0)]:
        tracker.add(text, t)
    tracker.add_turns([turn(0.0, 4.0, 0)])
    tracker.close()
    assert [words(s) for s in read(tracker.path)] == ["One. Two. Three."]


def test_speaker_tracker_places_a_word_once_the_turns_reach_past_it(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path, min_length=0.0)  # every speaker change closes a segment
    tracker.add(" Yes.", 1.0)
    tracker.add(" No", 1.5)
    tracker.add_turns([turn(0.0, 1.05, 0)])
    tracker.tick(2.0)
    assert not tracker._segments  # "Yes." is said from 1.0: the turns must reach past its first token, 1.1
    tracker.add_turns([turn(1.05, 1.3, 0), turn(1.3, 2.0, 1)])
    tracker.tick(2.0)
    assert len(tracker) == 1  # placed, then closed by "No", speaker 1's
    tracker.close()
    assert [(word_speakers(s), words(s)) for s in read(tracker.path)] == [([0], "Yes."), ([1], "No")]


def test_speaker_tracker_closes_a_segment_after_a_pause(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path)
    tracker.add(" Okay", 1.0)
    tracker.add_turns([turn(0.0, 2.0, 0), turn(2.0, 21.5, None)])
    tracker.tick(21.5)
    assert len(tracker) == 0  # 19.5 s since the last speech
    tracker.add_turns([turn(21.5, 22.0, None)])
    tracker.tick(22.0)
    assert len(tracker) == 1 and word_speakers(read(tracker.path)[0]) == [0]
    tracker.add("ay", 22.5)  # a word written doesn't grow
    tracker.add_turns([turn(22.0, 23.0, 0)])
    tracker.close()
    assert [words(s) for s in read(tracker.path)] == ["Okay", "ay"]


def test_speaker_tracker_goes_by_a_words_start_as_its_end_comes_late(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path, min_length=0.0)
    # "NVIDIA." starts at 9.1, but its last tokens (and the period) come after speaker 1 starts at 9.3
    for text, t in [(" N", 9.1), ("VI", 9.3), ("DIA", 9.4), (".", 9.6), (" Hi", 9.6)]:
        tracker.add(text, t)
    tracker.add_turns([turn(8.0, 9.3, 0), turn(9.3, 10.5, 1)])
    tracker.close()
    assert [(word_speakers(s), words(s)) for s in read(tracker.path)] == [([0], "NVIDIA."), ([1], "Hi")]


def test_speaker_tracker_gives_a_word_no_one_talks_over_to_the_nearest_speaker(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path)
    tracker.add(" um", 5.0)
    tracker.add_turns([turn(0.0, 2.0, 0), turn(2.0, 7.0, None), turn(7.0, 9.0, 1)])
    tracker.close()
    assert word_speakers(read(tracker.path)[0]) == [1]  # 1.7 s after it, against 2.8 s before


def test_speaker_tracker_without_any_speech_gives_no_speaker(tmp_path: Path) -> None:
    tracker = make_tracker(tmp_path)
    tracker.add(" hm", 1.0)
    tracker.close()
    assert word_speakers(read(tracker.path)[0]) == [None]


EARLIER: list[dict[str, Any]] = [{"segment_id": 1, "start": 0.5, "end": 4.0,
            "text": [{"word": "Before.", "start": 0.5, "end": 4.0, "speaker": 1}]}]


def test_speaker_tracker_carries_on_the_segments_an_earlier_run_wrote(tmp_path: Path) -> None:
    tracker = SpeakerSegmentTracker(tmp_path / "segments.json", 20.0, 0.0, token_seconds=0.1, margin=0.2,
                                    segments=EARLIER, start=4.0)
    assert read(tracker.path) == EARLIER  # kept as they were
    tracker.add(" After.", 4.5)
    tracker.add_turns([turn(4.0, 5.0, 0)])
    tracker.close()
    segments = read(tracker.path)
    assert segments[0] == EARLIER[0]
    assert [(s["segment_id"], s["start"], word_speakers(s), words(s)) for s in segments[1:]] == [
        (2, 4.5, [0], "After.")]


def test_segment_tracker_carries_on_the_segments_an_earlier_run_wrote(tmp_path: Path) -> None:
    earlier = [{**EARLIER[0], "text": [{k: v for k, v in w.items() if k != "speaker"} for w in EARLIER[0]["text"]]}]
    tracker = SegmentTracker(tmp_path / "segments.json", 20.0, 0.0, chunk_seconds=1.0, segments=earlier, start=4.0)
    assert read(tracker.path) == earlier
    tracker.add("After.", 4.5)  # the first chunk after start: its span begins at start, not 3.5
    tracker.close()
    segments = read(tracker.path)
    assert segments[0] == earlier[0]
    assert [(s["segment_id"], s["start"], s["end"], words(s)) for s in segments[1:]] == [(2, 4.0, 4.5, "After.")]

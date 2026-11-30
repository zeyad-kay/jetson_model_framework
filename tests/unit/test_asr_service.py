"""The ASR service (asr_service/): PcmReader reading audio.pcm chunk by chunk as it grows, Nemotron
decoding the chunks it is fed (with stand-ins for the processor and generate()), and with diarize
stamping tokens with their frames and diarizing (with stand-ins for the diarizer),
SpeakerSegmentTracker, and ASRService's steps and output marker (with stand-in models)."""

import json
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import make_session, wait_until
from asr_service.reader import PcmReader
from asr_service.config import Config
from asr_service.model import Nemotron, _FragmentStreamer, _TokenTimedStreamer
from asr_service.segments import SpeakerSegmentTracker
from asr_service.service import ASRService
from common.io import done_marker, write_done
from common.model import StreamingModel


def read(path):
    return json.loads(path.read_text())


def pcm(*values) -> bytes:
    return np.array(values, dtype="<i2").tobytes()


# --- PcmReader --------------------------------------------------------------------------

def span(index):
    """Chunks of 4 samples, every 3: they overlap by 1."""
    return 3 * index, 3 * index + 4


def test_pcm_reader_hands_out_each_chunk_once_recorded_then_the_rest(tmp_path):
    path = tmp_path / "audio.pcm"
    reader = PcmReader(path, span)
    assert reader.read() is None  # not created yet
    path.write_bytes(pcm(16384, -16384, 0) + b"\x01")  # and half of the next sample
    assert reader.read() is None  # not a chunk yet
    with path.open("ab") as f:
        f.write(b"\x00" + pcm(*range(5, 10)))  # completes the sample, then 5 more: 9
    first = reader.read()
    assert first["samples"].dtype == np.float32
    assert first["samples"].tolist() == [0.5, -0.5, 0.0, 1 / 32768] and first["final"] is False
    second = reader.read()
    assert (second["samples"] * 32768).tolist() == [1, 5, 6, 7] and second["final"] is False
    assert reader.read() is None  # samples 6 to 8 are fewer than a chunk
    write_done(path)
    last = reader.read()
    assert (last["samples"] * 32768).tolist() == [7, 8, 9] and last["final"] is True  # the rest
    with pytest.raises(EOFError):
        reader.read()
    reader.close()


def test_pcm_reader_ending_on_a_whole_chunk_still_hands_out_the_rest(tmp_path):
    path = tmp_path / "audio.pcm"
    path.write_bytes(pcm(*range(1, 5)))
    write_done(path)
    reader = PcmReader(path, span)
    assert reader.read()["final"] is False
    last = reader.read()
    assert (last["samples"] * 32768).tolist() == [4] and last["final"] is True  # the overlap
    reader.close()


def test_pcm_reader_of_a_file_complete_without_audio_gives_one_final_read(tmp_path):
    path = tmp_path / "audio.pcm"
    write_done(path)  # no stream was ever published
    reader = PcmReader(path, span)
    inputs = reader.read()
    assert inputs["final"] is True and len(inputs["samples"]) == 0
    with pytest.raises(EOFError):
        reader.read()
    reader.close()


# --- Nemotron's chunking ----------------------------------------------------------------

class FakeExtractor:
    hop_length = 10
    n_fft = 20


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True, group_tokens=True):
        if group_tokens:  # as ParakeetTokenizer: repeats merged, CTC-style
            ids = [i for n, i in enumerate(ids) if n == 0 or ids[n - 1] != i]
        return "".join(f" w{i}" for i in ids if i != 0)  # 0: the prompt, a special token


class FakeFeatures(dict):
    def to(self, device, dtype=None):
        return self


class FakeProcessor:
    """Chunks of 25 samples (3 mel frames), then 40 (2 frames) every 20 samples: they overlap by 20."""

    num_samples_first_audio_chunk = 25
    num_mel_frames_first_audio_chunk = 3
    num_samples_per_audio_chunk = 40
    num_mel_frames_per_audio_chunk = 2
    feature_extractor = FakeExtractor()
    tokenizer = FakeTokenizer()

    def __init__(self):
        self.calls = []  # (audio, is_first)

    def __call__(self, audio, sampling_rate, is_streaming, is_first_audio_chunk, language, return_tensors):
        self.calls.append((audio.tolist(), is_first_audio_chunk))
        return FakeFeatures(input_features=audio.reshape(1, -1, 1), num_lookahead_tokens=6)


class FakeRNNT:
    """Stands in for the model's streaming generate(): one token per chunk, numbered from 1."""

    device = "cpu"
    dtype = None

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.chunks = []
        self.kwargs = None
        self.ended = threading.Event()

    def generate(self, input_features, streamer, **kwargs):
        self.kwargs = kwargs
        streamer.put(np.array([0]))  # the prompt
        for chunk in input_features:
            self.chunks.append(chunk.reshape(-1).tolist())
            if len(self.chunks) == self.fail_on:
                raise ValueError("decoding failed")
            streamer.put(np.array([len(self.chunks)]))
        streamer.end()
        self.ended.set()


def make_nemotron(rnnt=None) -> Nemotron:
    model = object.__new__(Nemotron)  # without loading weights
    model.sampling_rate = 10  # so seconds = samples / 10
    model.language = "en-US"
    model.diarize = False
    model._end_timeout = 5
    model._processor = FakeProcessor()
    model._model = rnnt or FakeRNNT()
    model._reset()
    return model


def samples(start, stop, final=False):
    return {"samples": np.arange(start, stop, dtype=np.float32), "final": final}


def chunk(model, index):
    """Chunk index of the audio 0, 1, 2, ..."""
    return samples(*model.chunk_span(index))


def test_nemotron_chunk_spans_overlap_by_the_extractors_window():
    model = make_nemotron()
    # the first chunk; then from its 3 mel frames (30 samples) less n_fft // 2, every 2 frames
    assert [model.chunk_span(i) for i in range(4)] == [(0, 25), (20, 60), (40, 80), (60, 100)]


def test_nemotron_decodes_each_chunk_as_it_is_fed():
    model = make_nemotron()
    model.start()
    assert model.predict(chunk(model, 0)) == {"fragments": [(" w1", 2.5)], "seconds": 2.5}
    assert model.predict(chunk(model, 1)) == {"fragments": [(" w2", 6.0)], "seconds": 6.0}
    assert model.predict(chunk(model, 2)) == {"fragments": [(" w3", 8.0)], "seconds": 8.0}
    calls = model._processor.calls
    assert [(audio[0], len(audio), first) for audio, first in calls] == [(0, 25, True), (20, 40, False), (40, 40, False)]
    assert model._model.chunks[0] == [0, 1, 2]  # the first chunk's mel frames only
    assert model._model.kwargs == {"num_lookahead_tokens": 6}

    # The rest, from the next chunk's begin, padded with silence; then the decoding ends.
    out = model.predict(samples(60, 85, final=True))
    assert out == {"fragments": [(" w4", 8.5)], "seconds": 8.5}
    assert calls[-1][0] == list(range(60, 85)) + [0] * 15
    assert model._model.ended.is_set()
    model.stop()


def test_fragment_streamer_keeps_repeated_tokens():
    streamer = _FragmentStreamer(FakeTokenizer(), lambda: 1.0)
    streamer.put(np.array([5]))
    streamer.put(np.array([5]))  # RNN-T: a second emission, as the "s" "s" of "pressure"
    assert streamer.take() == [(" w5", 1.0), (" w5", 1.0)]


def test_nemotron_rejects_samples_that_are_not_the_next_chunk():
    model = make_nemotron()
    model.start()
    with pytest.raises(ValueError, match="chunk 0 is 25 samples, not 10"):
        model.predict(samples(0, 10))
    with pytest.raises(ValueError, match="or fewer"):
        model.predict(samples(0, 30, final=True))
    assert model._processor.calls == []
    model.stop()


def test_nemotron_final_with_less_than_a_chunk_pads_the_first_chunk():
    model = make_nemotron()
    model.start()
    out = model.predict(samples(1, 11, final=True))
    assert out == {"fragments": [(" w1", 1.0)], "seconds": 1.0}
    assert model._processor.calls == [(list(range(1, 11)) + [0] * 15, True)]


def test_nemotron_final_without_new_audio_feeds_no_chunk():
    model = make_nemotron()
    model.start()
    model.predict(chunk(model, 0))  # samples 0 to 24, whose mel frames reach 30
    out = model.predict(samples(20, 25, final=True))  # the rest: only the overlap
    assert out == {"fragments": [], "seconds": 2.5}
    assert len(model._model.chunks) == 1 and model._model.ended.is_set()


def test_nemotron_final_without_any_audio_never_starts_decoding():
    model = make_nemotron()
    model.start()
    assert model.predict(samples(0, 0, final=True)) == {"fragments": [], "seconds": 0.0}
    assert model._model.kwargs is None
    model.stop()


def test_nemotron_raises_when_generate_fails():
    model = make_nemotron(FakeRNNT(fail_on=2))
    model.start()
    model.predict(chunk(model, 0))
    with pytest.raises(RuntimeError, match="generate"):
        model.predict(chunk(model, 1))
    model.stop()


def test_nemotron_stop_ends_the_decoding_and_start_begins_from_scratch():
    first = FakeRNNT()
    model = make_nemotron(first)
    with pytest.raises(RuntimeError, match="before start"):
        model.predict(chunk(model, 0))
    model.start()
    model.predict(chunk(model, 0))
    model.predict(chunk(model, 1))
    model.stop()
    assert first.ended.wait(5)
    model.stop()  # twice is fine

    model._model = second = FakeRNNT()
    model.start()
    assert model.predict(chunk(model, 0)) == {"fragments": [(" w1", 2.5)], "seconds": 2.5}
    assert second.chunks == [[0, 1, 2]]
    model.stop()


# --- Nemotron with diarize --------------------------------------------------------------

def test_token_timed_streamer_stamps_tokens_with_the_decoders_frame():
    streamer = _TokenTimedStreamer(FakeTokenizer(), blank_id=99, frame_seconds=0.08, max_symbols_per_step=2)
    for token in [99, 1, 2, 3, 99, 99, 4]:  # the start token, then a token per step
        streamer.put(np.array([token]))
    streamer.end()
    # 1 and 2 on frame 0; two tokens in a row move on to frame 1 (3); two blanks to frame 3 (4)
    assert streamer.take() == [(" w1", 0.0), (" w2", 0.0), (" w3", 0.08), (" w4", 0.24)]


class FakeDiarProcessor:
    """Chunks of 30 samples, every 20 (2 frames of 10 samples), starting 5 samples before their first frame."""

    num_samples_first_audio_chunk = 30
    num_samples_per_audio_chunk = 30
    num_mel_frames_per_step = 2
    feature_extractor = SimpleNamespace(hop_length=10, n_fft=10)

    def __init__(self):
        self.calls = []  # (first sample, length, is_first, is_last)

    def audio_chunk_start(self, mel_frame_idx):
        return mel_frame_idx * 10 - 5

    def __call__(self, audio, sampling_rate, is_streaming, is_first_audio_chunk, is_last_audio_chunk, return_tensors):
        self.calls.append((int(audio[0]), len(audio), is_first_audio_chunk, is_last_audio_chunk))
        return {"audio": audio, "last": is_last_audio_chunk}


def speakers(*labels):
    """Probabilities of 2 speakers, a frame per label: 0 or 1 talking, None no one, "both" both (1 more likely)."""
    rows = {0: [0.9, 0.1], 1: [0.1, 0.9], None: [0.2, 0.3], "both": [0.6, 0.8]}
    return np.array([rows[label] for label in labels])


def make_diarized(frames):
    """A Nemotron with diarize (on the stand-ins above) whose diarizer scores each chunk as frames gives next."""
    model = object.__new__(Nemotron)
    model.sampling_rate = 10  # so a frame (10 samples) is 1 s
    model.language = "en-US"
    model.diarize = True
    model._end_timeout = 5
    model._processor = FakeProcessor()
    model._model = FakeRNNT()
    model._model.config = SimpleNamespace(blank_token_id=99, max_symbols_per_step=10,
                                          encoder_config=SimpleNamespace(subsampling_factor=8))
    model.speaker_threshold = 0.5
    model._diar_processor = FakeDiarProcessor()
    frames = iter(frames)
    model._diar_forward = lambda inputs: next(frames)
    model._reset()
    return model


def test_diarized_nemotron_scores_the_diarizers_chunks_as_the_audio_completes_them():
    model = make_diarized([speakers(0, 0), speakers(0, None), speakers(1, 1), speakers("both", None),
                           speakers(0, 0)])
    model.start()
    out = model.predict(chunk(model, 0))  # samples 0 to 24: not a diarizer chunk yet
    assert out["turns"] == [] and out["seconds"] == 2.5
    assert model.predict(chunk(model, 1))["turns"] == [  # to 59: its chunks [0, 30) and [15, 45)
        {"start": 0.0, "end": 3.0, "speaker": 0},
        {"start": 3.0, "end": 4.0, "speaker": None},
    ]
    assert model.predict(chunk(model, 2))["turns"] == [{"start": 4.0, "end": 6.0, "speaker": 1}]  # [35, 65)
    out = model.predict(samples(60, 85, final=True))  # [55, 85), then the rest from 75
    assert out["turns"] == [
        {"start": 6.0, "end": 7.0, "speaker": 1},  # with both talking, the more likely
        {"start": 7.0, "end": 8.0, "speaker": None},
        {"start": 8.0, "end": 8.5, "speaker": 0},  # cut at the end of the audio
    ]
    assert out["seconds"] == 8.5
    assert model._diar_processor.calls == [(0, 30, True, False), (15, 30, False, False), (35, 30, False, False),
                                           (55, 30, False, False), (75, 10, False, True)]
    assert model._audio_start == 75  # the audio before the next chunk is let go
    model.stop()


def test_diarized_nemotron_with_less_than_a_chunk_diarizes_it_at_once():
    model = make_diarized([speakers(0)])
    model.start()
    out = model.predict(samples(1, 5, final=True))
    assert out["turns"] == [{"start": 0.0, "end": 0.4, "speaker": 0}]
    assert model._diar_processor.calls == [(1, 10, True, True)]  # padded to a window


def test_diarized_nemotron_without_audio_diarizes_nothing():
    model = make_diarized([])
    model.start()
    assert model.predict(samples(0, 0, final=True)) == {"fragments": [], "seconds": 0.0, "turns": []}
    assert model._diar_processor.calls == []


def test_diarized_nemotron_stamps_fragments_with_their_tokens_frames():
    model = make_diarized([speakers(0, 0)] * 2)
    model.start()
    assert model.token_seconds == 8.0  # hop_length 10 at 10 Hz, 8 mel frames per encoder frame
    # FakeRNNT decodes a token per chunk with no blanks between: all said on frame 0
    assert model.predict(chunk(model, 0))["fragments"] == [(" w1", 0.0)]
    assert model.predict(chunk(model, 1))["fragments"] == [(" w2", 0.0)]
    model.stop()


# --- SpeakerSegmentTracker --------------------------------------------------------------

def turn(start, end, speaker):
    return {"start": start, "end": end, "speaker": speaker}


def make_tracker(tmp_path, min_pause=20.0, min_length=20.0):
    return SpeakerSegmentTracker(tmp_path / "segments.json", min_pause, min_length, token_seconds=0.1, margin=0.2)


def words(segment):
    return " ".join(w["word"] for w in segment["text"])


def word_speakers(segment):
    return [w["speaker"] for w in segment["text"]]


def test_speaker_tracker_closes_at_a_speaker_change_once_min_length_long(tmp_path):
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


def test_speaker_tracker_keeps_speakers_together_until_min_length(tmp_path):
    tracker = make_tracker(tmp_path, min_length=20.0)
    for text, t in [(" Hello", 0.0), (" there.", 0.5), (" Hi.", 2.0), (" Pulse?", 4.0)]:
        tracker.add(text, t)
    tracker.add_turns([turn(0.0, 1.5, 0), turn(1.5, 3.5, 1), turn(3.5, 5.0, 0)])
    tracker.tick(5.0)
    assert len(tracker) == 0  # two speaker changes, but only 4.1 s of audio
    tracker.close()
    segments = read(tracker.path)
    assert [(word_speakers(s), words(s)) for s in segments] == [([0, 0, 1, 0], "Hello there. Hi. Pulse?")]


def test_speaker_tracker_ends_a_long_segment_with_the_turn_that_reaches_min_length(tmp_path):
    tracker = make_tracker(tmp_path, min_length=1.0)
    for text, t in [(" One.", 0.0), (" Two.", 0.5), (" Three.", 1.5), (" Four.", 2.0), (" Five.", 3.0)]:
        tracker.add(text, t)
    tracker.add_turns([turn(0.0, 0.4, 0), turn(0.4, 2.9, 1), turn(2.9, 4.0, 0)])
    tracker.close()
    # 1 s is reached during speaker 1's turn ("Three." ends 1.6 s in): it closes once that turn is over
    segments = read(tracker.path)
    assert [(word_speakers(s), words(s)) for s in segments] == [
        ([0, 1, 1, 1], "One. Two. Three. Four."), ([0], "Five.")]


def test_speaker_tracker_does_not_split_one_speakers_long_turn(tmp_path):
    tracker = make_tracker(tmp_path, min_length=1.0)
    for text, t in [(" One.", 0.0), (" Two.", 1.5), (" Three.", 3.0)]:
        tracker.add(text, t)
    tracker.add_turns([turn(0.0, 4.0, 0)])
    tracker.close()
    assert [words(s) for s in read(tracker.path)] == ["One. Two. Three."]


def test_speaker_tracker_places_a_word_once_the_turns_reach_past_it(tmp_path):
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


def test_speaker_tracker_closes_a_segment_after_a_pause(tmp_path):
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


def test_speaker_tracker_goes_by_a_words_start_as_its_end_comes_late(tmp_path):
    tracker = make_tracker(tmp_path, min_length=0.0)
    # "NVIDIA." starts at 9.1, but its last tokens (and the period) come after speaker 1 starts at 9.3
    for text, t in [(" N", 9.1), ("VI", 9.3), ("DIA", 9.4), (".", 9.6), (" Hi", 9.6)]:
        tracker.add(text, t)
    tracker.add_turns([turn(8.0, 9.3, 0), turn(9.3, 10.5, 1)])
    tracker.close()
    assert [(word_speakers(s), words(s)) for s in read(tracker.path)] == [([0], "NVIDIA."), ([1], "Hi")]


def test_speaker_tracker_gives_a_word_no_one_talks_over_to_the_nearest_speaker(tmp_path):
    tracker = make_tracker(tmp_path)
    tracker.add(" um", 5.0)
    tracker.add_turns([turn(0.0, 2.0, 0), turn(2.0, 7.0, None), turn(7.0, 9.0, 1)])
    tracker.close()
    assert word_speakers(read(tracker.path)[0]) == [1]  # 1.7 s after it, against 2.8 s before


def test_speaker_tracker_without_any_speech_gives_no_speaker(tmp_path):
    tracker = make_tracker(tmp_path)
    tracker.add(" hm", 1.0)
    tracker.close()
    assert word_speakers(read(tracker.path)[0]) == [None]


# --- ASRService -------------------------------------------------------------------------

class FakeNemotron(StreamingModel):
    """Stands in for Nemotron, decoding 1 s chunks that don't overlap: "Patient is stable." at 1 s
    once it has any audio. With diarize, "Hello." by speaker 0, then "Hi." by speaker 1, in the
    first chunk instead, and "turns" in every output. With fail, the predict() after that raises."""

    chunk_seconds = 1.0
    token_seconds = 0.08
    sampling_rate = 16000
    language = "en-US"

    def __init__(self, fail=False, diarize=False):
        self.fail = fail
        self.diarize = diarize
        self.calls = []
        self.received = 0
        self.said = False

    def chunk_span(self, index):
        size = int(self.chunk_seconds * self.sampling_rate)
        return index * size, (index + 1) * size

    def start(self):
        self.calls.append("start")
        self.received, self.said = 0, False

    def predict(self, inputs):
        if self.said and self.fail:
            raise RuntimeError("model failed")
        self.received += len(inputs["samples"])
        fragments, turns = [], []
        if self.received and not self.said:
            self.said = True
            if self.diarize:
                fragments, turns = [(" Hello.", 0.1), (" Hi.", 0.6)], [turn(0.0, 0.5, 0), turn(0.5, 1.0, 1)]
            else:
                fragments = [("Patient ", 1.0), ("is stable.", 1.0)]
        if inputs["final"]:
            self.calls.append("final")
        out = {"fragments": fragments, "seconds": self.received / self.sampling_rate}
        if self.diarize:
            out["turns"] = turns
        return out

    def stop(self):
        self.calls.append("stop")


def make_asr_service(sessions_dir, model, abandon_timeout=1800.0, diarize=False) -> ASRService:
    service = ASRService(Config(sessions_dir=str(sessions_dir), poll_interval=0.01, status_path=None,
                                abandon_timeout=abandon_timeout, diarize=diarize))
    service.load_model = lambda: model
    service._scan_interval = 0.01
    return service


@pytest.fixture(autouse=True)
def logs(caplog):
    caplog.set_level(logging.INFO, logger="asr_service")


def finished(caplog):
    return "session s1 finished" in caplog.text


@pytest.fixture
def recorded(tmp_path):
    session_dir = make_session(tmp_path, "s1")
    (session_dir / "audio" / "audio.pcm").write_bytes(b"\0" * 32000)  # 1 s: a chunk
    return session_dir


def segment_ids(session_dir):
    return [s["segment_id"] for s in read(session_dir / "transcript" / "segments.json")]


def test_transcribes_until_audio_pcm_is_complete_and_marks_segments_json(recorded, run_service, caplog):
    model = FakeNemotron()
    run_service(make_asr_service(recorded.parent, model))
    transcript = recorded / "transcript"

    assert wait_until(lambda: model.said)
    assert segment_ids(recorded) == []  # the segment is still open
    assert not wait_until(lambda: finished(caplog), timeout=0.3)  # still recording
    with (recorded / "audio" / "audio.pcm").open("ab") as f:
        f.write(b"\0" * 3200)  # less than a chunk: handed out once the audio is complete
    assert not wait_until(lambda: model.received > 16000, timeout=0.3)
    write_done(recorded / "audio" / "audio.pcm")  # the server stops recording
    assert wait_until(lambda: finished(caplog))

    assert model.calls == ["start", "final", "stop"]
    assert model.received == 17600  # every sample, once
    assert read(done_marker(transcript / "segments.json")) == {"status": "ok"}
    assert segment_ids(recorded) == [1]  # the last segment, written before the marker
    words = [w["word"] for w in read(transcript / "segments.json")[0]["text"]]
    assert words == ["Patient", "is", "stable."]
    assert not (transcript / "transcript.jsonl").exists()


def test_a_failing_model_marks_segments_json_failed(recorded, run_service, caplog):
    model = FakeNemotron(fail=True)
    run_service(make_asr_service(recorded.parent, model))
    assert wait_until(lambda: model.said)
    with (recorded / "audio" / "audio.pcm").open("ab") as f:
        f.write(b"\0" * 32000)  # the next chunk, whose predict() fails
    assert wait_until(lambda: finished(caplog))
    assert "session s1 failed" in caplog.text
    assert model.calls[-1] == "stop"
    assert read(recorded / "transcript" / "segments.json.done") == {"status": "failed"}
    assert segment_ids(recorded) == [1]  # what was transcribed before the failure


def test_audio_complete_without_being_recorded_ends_at_once(tmp_path, run_service, caplog):
    session = make_session(tmp_path, "s1")
    write_done(session / "audio" / "audio.pcm")  # no stream was ever published
    model = FakeNemotron()
    run_service(make_asr_service(tmp_path, model))
    assert wait_until(lambda: finished(caplog))
    assert model.calls == ["start", "final", "stop"]
    assert read(session / "transcript" / "segments.json.done") == {"status": "ok"}
    assert segment_ids(session) == []


def test_audio_never_marked_complete_is_given_up_on(recorded, run_service, caplog):
    run_service(make_asr_service(recorded.parent, FakeNemotron(), abandon_timeout=0.3))
    assert wait_until(lambda: finished(caplog))
    assert "giving up on session s1" in caplog.text
    assert read(recorded / "transcript" / "segments.json.done") == {"status": "abandoned"}
    assert segment_ids(recorded) == [1]


def test_shutdown_before_the_audio_is_complete_leaves_the_session_to_redo(recorded, run_service, caplog):
    model = FakeNemotron()
    runner = run_service(make_asr_service(recorded.parent, model))
    assert wait_until(lambda: model.said)
    runner.stop()
    assert finished(caplog) and "interrupted by shutdown" in caplog.text
    assert model.calls == ["start", "stop"]
    assert segment_ids(recorded) == [1]  # the audio so far was transcribed
    assert not (recorded / "transcript" / "segments.json.done").exists()


def test_sessions_already_transcribed_are_skipped(recorded, run_service, caplog):
    write_done(recorded / "transcript" / "segments.json")
    model = FakeNemotron()
    run_service(make_asr_service(recorded.parent, model))
    assert wait_until(lambda: "waiting for a session" in caplog.text)
    assert not wait_until(lambda: "session s1 started" in caplog.text, timeout=0.2)
    assert model.calls == []


def test_diarizing_writes_each_words_speaker(recorded, run_service, caplog):
    run_service(make_asr_service(recorded.parent, FakeNemotron(diarize=True), diarize=True))
    write_done(recorded / "audio" / "audio.pcm")
    assert wait_until(lambda: finished(caplog))
    segments = read(recorded / "transcript" / "segments.json")
    # both turns in one segment: it is shorter than ASR_SEGMENT_MIN_LENGTH
    assert [(s["segment_id"], word_speakers(s), words(s)) for s in segments] == [(1, [0, 1], "Hello. Hi.")]
    assert read(recorded / "transcript" / "segments.json.done") == {"status": "ok"}

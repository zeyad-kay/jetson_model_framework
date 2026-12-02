"""Nemotron with diarize (asr_service/model.py): stamping tokens with the decoder's frames, and
diarizing the audio as it completes the diarizer's chunks, with stand-ins for the diarizer."""

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, Union

import numpy as np

from asr_fakes import FakeProcessor, FakeRNNT, FakeTokenizer, chunk, samples
from asr_service.model import Nemotron, _TokenTimedStreamer


def test_token_timed_streamer_stamps_tokens_with_the_decoders_frame() -> None:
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

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, bool, bool]] = []  # (first sample, length, is_first, is_last)

    def audio_chunk_start(self, mel_frame_idx: int) -> int:
        return mel_frame_idx * 10 - 5

    def __call__(self, audio: np.ndarray, sampling_rate: int, is_streaming: bool, is_first_audio_chunk: bool,
                 is_last_audio_chunk: bool, return_tensors: str) -> dict[str, Any]:
        self.calls.append((int(audio[0]), len(audio), is_first_audio_chunk, is_last_audio_chunk))
        return {"audio": audio, "last": is_last_audio_chunk}


def speakers(*labels: Union[int, str, None]) -> np.ndarray:
    """Probabilities of 2 speakers, a frame per label: 0 or 1 talking, None no one, "both" both (1 more likely)."""
    rows = {0: [0.9, 0.1], 1: [0.1, 0.9], None: [0.2, 0.3], "both": [0.6, 0.8]}
    return np.array([rows[label] for label in labels])


def make_diarized(frames: Iterable[np.ndarray]) -> Nemotron:
    """A Nemotron with diarize (on the stand-ins above) whose diarizer scores each chunk as frames gives next."""
    model: Any = object.__new__(Nemotron)  # its parts are stand-ins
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


def test_diarized_nemotron_scores_the_diarizers_chunks_as_the_audio_completes_them() -> None:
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


def test_diarized_nemotron_with_less_than_a_chunk_diarizes_it_at_once() -> None:
    model = make_diarized([speakers(0)])
    model.start()
    out = model.predict(samples(1, 5, final=True))
    assert out["turns"] == [{"start": 0.0, "end": 0.4, "speaker": 0}]
    assert model._diar_processor.calls == [(1, 10, True, True)]  # padded to a window


def test_diarized_nemotron_without_audio_diarizes_nothing() -> None:
    model = make_diarized([])
    model.start()
    assert model.predict(samples(0, 0, final=True)) == {"fragments": [], "seconds": 0.0, "turns": []}
    assert model._diar_processor.calls == []


def test_diarized_nemotron_stamps_fragments_with_their_tokens_frames() -> None:
    model = make_diarized([speakers(0, 0)] * 2)
    model.start()
    assert model.token_seconds == 8.0  # hop_length 10 at 10 Hz, 8 mel frames per encoder frame
    # FakeRNNT decodes a token per chunk with no blanks between: all said on frame 0
    assert model.predict(chunk(model, 0))["fragments"] == [(" w1", 0.0)]
    assert model.predict(chunk(model, 1))["fragments"] == [(" w2", 0.0)]
    model.stop()

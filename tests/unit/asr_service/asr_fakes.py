"""Stand-ins shared by the ASR service's tests: Nemotron without its weights (a fake processor,
tokenizer and streaming generate()), and helpers for segments.json's turns and words."""

import json
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

from asr_service.model import Nemotron


def read(path: Path) -> Any:
    return json.loads(path.read_text())


class FakeExtractor:
    hop_length = 10
    n_fft = 20


class FakeTokenizer:
    def decode(self, ids: list[int], skip_special_tokens: bool = True, group_tokens: bool = True) -> str:
        if group_tokens:  # as ParakeetTokenizer: repeats merged, CTC-style
            ids = [i for n, i in enumerate(ids) if n == 0 or ids[n - 1] != i]
        return "".join(f" w{i}" for i in ids if i != 0)  # 0: the prompt, a special token


class FakeFeatures(dict):
    def to(self, device: Any, dtype: Any = None) -> "FakeFeatures":
        return self


class FakeProcessor:
    """Chunks of 25 samples (3 mel frames), then 40 (2 frames) every 20 samples: they overlap by 20."""

    num_samples_first_audio_chunk = 25
    num_mel_frames_first_audio_chunk = 3
    num_samples_per_audio_chunk = 40
    num_mel_frames_per_audio_chunk = 2
    feature_extractor = FakeExtractor()
    tokenizer = FakeTokenizer()

    def __init__(self) -> None:
        self.calls: list[tuple[list[float], bool]] = []  # (audio, is_first)

    def __call__(self, audio: np.ndarray, sampling_rate: int, is_streaming: bool, is_first_audio_chunk: bool,
                 language: str, return_tensors: str) -> FakeFeatures:
        self.calls.append((audio.tolist(), is_first_audio_chunk))
        return FakeFeatures(input_features=audio.reshape(1, -1, 1), num_lookahead_tokens=6)


class FakeRNNT:
    """Stands in for the model's streaming generate(): one token per chunk, numbered from 1."""

    device = "cpu"
    dtype = None

    def __init__(self, fail_on: Optional[int] = None) -> None:
        self.fail_on = fail_on
        self.chunks: list[list[float]] = []
        self.kwargs: Optional[dict[str, Any]] = None
        self.ended = threading.Event()

    def generate(self, input_features: Any, streamer: Any, **kwargs: Any) -> None:
        self.kwargs = kwargs
        streamer.put(np.array([0]))  # the prompt
        for chunk in input_features:
            self.chunks.append(chunk.reshape(-1).tolist())
            if len(self.chunks) == self.fail_on:
                raise ValueError("decoding failed")
            streamer.put(np.array([len(self.chunks)]))
        streamer.end()
        self.ended.set()


def make_nemotron(rnnt: Optional[FakeRNNT] = None) -> Nemotron:
    model: Any = object.__new__(Nemotron)  # without loading weights; its parts are stand-ins
    model.sampling_rate = 10  # so seconds = samples / 10
    model.language = "en-US"
    model.diarize = False
    model._end_timeout = 5
    model._processor = FakeProcessor()
    model._model = rnnt or FakeRNNT()
    model._reset()
    return model


def samples(start: int, stop: int, final: bool = False) -> dict[str, Any]:
    return {"samples": np.arange(start, stop, dtype=np.float32), "final": final}


def chunk(model: Nemotron, index: int) -> dict[str, Any]:
    """Chunk index of the audio 0, 1, 2, ..."""
    return samples(*model.chunk_span(index))


def turn(start: float, end: float, speaker: Optional[int]) -> dict[str, Any]:
    return {"start": start, "end": end, "speaker": speaker}


def words(segment: dict) -> str:
    return " ".join(w["word"] for w in segment["text"])


def word_speakers(segment: dict) -> list[Optional[int]]:
    return [w["speaker"] for w in segment["text"]]

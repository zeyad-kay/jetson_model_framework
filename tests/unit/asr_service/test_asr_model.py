"""Nemotron (asr_service/model.py) decoding the chunks it is fed, with stand-ins for the processor
and generate() (asr_fakes.py): the chunks' spans, what each decodes to, the final chunk,
failures, and starting again."""

import numpy as np
import pytest

from asr_fakes import FakeRNNT, FakeTokenizer, chunk, make_nemotron, samples
from asr_service.model import _FragmentStreamer


def test_nemotron_chunk_spans_overlap_by_the_extractors_window() -> None:
    model = make_nemotron()
    # the first chunk; then from its 3 mel frames (30 samples) less n_fft // 2, every 2 frames
    assert [model.chunk_span(i) for i in range(4)] == [(0, 25), (20, 60), (40, 80), (60, 100)]


def test_nemotron_decodes_each_chunk_as_it_is_fed() -> None:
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


def test_fragment_streamer_keeps_repeated_tokens() -> None:
    streamer = _FragmentStreamer(FakeTokenizer(), lambda: 1.0)
    streamer.put(np.array([5]))
    streamer.put(np.array([5]))  # RNN-T: a second emission, as the "s" "s" of "pressure"
    assert streamer.take() == [(" w5", 1.0), (" w5", 1.0)]


def test_nemotron_rejects_samples_that_are_not_the_next_chunk() -> None:
    model = make_nemotron()
    model.start()
    with pytest.raises(ValueError, match="chunk 0 is 25 samples, not 10"):
        model.predict(samples(0, 10))
    with pytest.raises(ValueError, match="or fewer"):
        model.predict(samples(0, 30, final=True))
    assert model._processor.calls == []
    model.stop()


def test_nemotron_final_with_less_than_a_chunk_pads_the_first_chunk() -> None:
    model = make_nemotron()
    model.start()
    out = model.predict(samples(1, 11, final=True))
    assert out == {"fragments": [(" w1", 1.0)], "seconds": 1.0}
    assert model._processor.calls == [(list(range(1, 11)) + [0] * 15, True)]


def test_nemotron_final_without_new_audio_feeds_no_chunk() -> None:
    model = make_nemotron()
    model.start()
    model.predict(chunk(model, 0))  # samples 0 to 24, whose mel frames reach 30
    out = model.predict(samples(20, 25, final=True))  # the rest: only the overlap
    assert out == {"fragments": [], "seconds": 2.5}
    assert len(model._model.chunks) == 1 and model._model.ended.is_set()


def test_nemotron_final_without_any_audio_never_starts_decoding() -> None:
    model = make_nemotron()
    model.start()
    assert model.predict(samples(0, 0, final=True)) == {"fragments": [], "seconds": 0.0}
    assert model._model.kwargs is None
    model.stop()


def test_nemotron_raises_when_generate_fails() -> None:
    model = make_nemotron(FakeRNNT(fail_on=2))
    model.start()
    model.predict(chunk(model, 0))
    with pytest.raises(RuntimeError, match="generate"):
        model.predict(chunk(model, 1))
    model.stop()


def test_nemotron_stop_ends_the_decoding_and_start_begins_from_scratch() -> None:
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

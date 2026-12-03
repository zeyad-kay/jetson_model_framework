import queue
import threading
from typing import Any, Callable, Iterator, Optional

import numpy as np

from common.model import StreamingModel
from common.singleton import SingletonMeta


class _FragmentStreamer:
    """generate() streamer that decodes each token as soon as it arrives, stamped with position().

    TextIteratorStreamer holds back the last word until the next word starts, so after a
    pause the word before it would come out stamped with the time of the word after it.
    This streamer decodes every token immediately and stamps it with position() as read
    when the token arrived. take() returns the (text, seconds) fragments decoded since
    the last take().
    """

    def __init__(self, tokenizer: Any, position: Callable[[], float]) -> None:
        self._tokenizer = tokenizer
        self._position = position
        self._lock = threading.Lock()
        self._fragments: list[tuple[str, float]] = []
        self._ids: list[int] = []
        self._prefix_offset = 0
        self._read_offset = 0

    def _emit(self, final: bool) -> None:
        # group_tokens=False: unlike CTC, RNN-T emits a repeated token ("s", "s") for each repeat.
        decode: Callable[[list[int]], str] = lambda ids: self._tokenizer.decode(
            ids, skip_special_tokens=True, group_tokens=False)
        prefix_text = decode(self._ids[self._prefix_offset : self._read_offset])
        new_text = decode(self._ids[self._prefix_offset :])
        # A trailing replacement char is a UTF-8 sequence still split across tokens.
        if len(new_text) > len(prefix_text) and (final or not new_text.endswith("�")):
            with self._lock:
                self._fragments.append((new_text[len(prefix_text) :], self._position()))
            self._prefix_offset = self._read_offset
            self._read_offset = len(self._ids)

    def put(self, value: Any) -> None:
        self._ids.extend(value.reshape(-1).tolist())
        self._emit(final=False)

    def end(self) -> None:
        self._emit(final=True)

    def take(self) -> list[tuple[str, float]]:
        with self._lock:
            fragments, self._fragments = self._fragments, []
        return fragments


class _TokenTimedStreamer(_FragmentStreamer):
    """_FragmentStreamer stamping each fragment with when its first token was said, to the
    encoder frame, rather than with the audio fed so far.

    Streaming generate() hands put() the decoder's start token, then the token of every
    decoding step, blanks included. Like generate(), the RNN-T decoder starts on encoder
    frame 0 and moves to the next frame on a blank, or after max_symbols_per_step tokens in
    a row on one frame; a token is said at the frame it is decoded on (frame_seconds each),
    as the processor's decode(durations=...) has it.
    """

    def __init__(self, tokenizer: Any, blank_id: int, frame_seconds: float, max_symbols_per_step: int) -> None:
        super().__init__(tokenizer, lambda: self._times[self._read_offset])
        self._blank_id = blank_id
        self._frame_seconds = frame_seconds
        self._max_symbols = max_symbols_per_step
        self._times: list[float] = []  # when each of _ids was said
        self._frame = 0  # the decoder's encoder frame
        self._symbols = 0  # tokens decoded on it so far
        self._started = False  # whether the start token was put

    def put(self, value: Any) -> None:
        tokens = value.reshape(-1).tolist()
        if not self._started:
            self._started = True  # the decoder's start token, not a decoding step
            return
        for token in tokens:  # a batch of one: the step's token
            if token == self._blank_id:
                self._frame += 1
                self._symbols = 0
                continue
            self._ids.append(token)
            self._times.append(self._frame * self._frame_seconds)
            self._symbols += 1
            if self._symbols >= self._max_symbols:
                self._frame += 1
                self._symbols = 0
        self._emit(final=False)


class _ChunkedGenerate:
    """model.generate() on its own thread, over mel chunks handed to it one at a time.

    Streaming generate() pulls the next chunk from its input_features generator once it has
    decoded every encoder frame of the chunks before it. feed() hands it a chunk and returns
    once generate() asks for the next one (or has ended), so that chunk is decoded. The
    token of the decoding step that asked comes out once the next chunk is fed, or at end().
    """

    def __init__(self, model: Any, inputs: dict) -> None:
        self._chunks: queue.Queue = queue.Queue()
        self._changed = threading.Condition()
        self._requested = 0  # chunks generate() has asked for
        self._fed = 0  # chunks handed to it
        self._done = False  # whether generate() has returned
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._run, args=(model, {**inputs, "input_features": self._features()}),
            name="asr-generate", daemon=True,
        )

    def _features(self) -> Iterator[Any]:
        while True:
            with self._changed:
                self._requested += 1
                self._changed.notify_all()
            chunk = self._chunks.get()
            if chunk is None:
                return
            yield chunk

    def _run(self, model: Any, kwargs: dict) -> None:
        try:
            model.generate(**kwargs)
        except BaseException as exc:  # handed to the caller of feed() / end()
            self._error = exc
        finally:
            with self._changed:
                self._done = True
                self._changed.notify_all()

    def _raise_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("the ASR model's generate() failed") from self._error

    def feed(self, chunk: Any) -> None:
        """Hands generate() the next chunk and waits until it is decoded."""
        self._chunks.put(chunk)
        self._fed += 1
        if self._fed == 1:
            self._thread.start()
        with self._changed:
            self._changed.wait_for(lambda: self._requested > self._fed or self._done)
        self._raise_error()

    def end(self, timeout: Optional[float] = None) -> None:
        """Tells generate() there are no more chunks and waits for it to decode the rest and return."""
        self._chunks.put(None)
        if self._fed == 0:
            return  # never started
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError(f"the ASR model's generate() did not end within {timeout:g}s")
        self._raise_error()


class Nemotron(StreamingModel, metaclass=SingletonMeta):
    """Realtime streaming ASR with nvidia/nemotron-3.5-asr-streaming-0.6b, and with diarize,
    who spoke when from nvidia/Nemotron-3-Diarization.

        model.start()
        model.predict({"samples": ..., "final": False})   # {"fragments": [(text, seconds)], "seconds"[, "turns"]}
        ...
        model.predict({"samples": ..., "final": True})    # the last fragments
        model.stop()

    The model decodes the audio in chunks, chunk_span(index) of the session's audio: the
    first one, then chunk_seconds long ones that overlap by the feature extractor's window.
    Each predict() is handed the next chunk, float32 mono samples at sampling_rate in
    [-1, 1) (see PcmReader), decodes it, and returns the text fragments (tokens) decoded
    meanwhile, and seconds, the end of the audio fed so far. A fragment can come out one
    chunk late: the last token of a chunk's decoding comes with the next chunk. With final,
    samples are the rest of the audio from the next chunk's begin (fewer than a chunk, maybe
    none): it is padded with silence into a last chunk and decoded if any of it hasn't been
    yet, and the decoding ends.

    Without diarize, each fragment is stamped with the end of the audio fed to the model when
    it came out (so accurate to about one chunk). With diarize, it is stamped with when its
    first token was said (to the encoder frame, token_seconds), and predict() also returns
    "turns": the diarizer's timeline of the audio it has scored since the last predict(), runs
    of {"start", "end", "speaker"}, in order, each starting where the one before ended.
    speaker is the most likely of those active (probability above speaker_threshold),
    numbered from 0 in order of first arrival in the session, or None where no one is.

    The diarizer has its own chunks (its processor's, for diarization_mode), which predict()
    cuts from the session's audio as soon as it has them: it scores audio about
    diarization_latency_ms behind what it was fed. With final, it scores the rest. Speaker
    numbers only hold within a session.

    The model's streaming generate() runs on a thread per session, pulling the chunks
    predict() hands it (see _ChunkedGenerate); predict() returns once they are decoded.
    """

    def __init__(
        self,
        model_id: str = "nvidia/nemotron-3.5-asr-streaming-0.6b",
        num_lookahead_tokens: int = 6,
        sampling_rate: int = 16000,
        language: str = "en-US",
        device: str = "cuda",
        end_timeout: float = 60.0,
        diarize: bool = True,
        diarization_model_id: str = "nvidia/Nemotron-3-Diarization",
        diarization_mode: str = "low_latency",
        speaker_threshold: float = 0.5,
    ) -> None:
        # Heavy imports are deferred so importing this module stays cheap.
        from transformers import AutoModelForAudioFrameClassification, AutoModelForRNNT, AutoProcessor

        self.sampling_rate = sampling_rate
        self.language = language
        self.diarize = diarize
        self.speaker_threshold = speaker_threshold
        self._end_timeout = end_timeout  # seconds the decoding of the final chunk may take
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForRNNT.from_pretrained(model_id).to(device)
        self._processor.set_num_lookahead_tokens(num_lookahead_tokens)
        self._diar_processor: Any = None  # with diarize
        self._diarizer: Any = None
        if diarize:
            self._diar_processor = AutoProcessor.from_pretrained(diarization_model_id)
            self._diar_processor.set_streaming_mode(diarization_mode)
            self._diarizer = AutoModelForAudioFrameClassification.from_pretrained(diarization_model_id).to(device).eval()
        self._reset()

    def _reset(self) -> None:
        self._started = False
        self._chunks_idx = 0  # the next chunk to feed: the number fed so far
        self._audio_end = 0  # samples fed to the model
        self._streamer: Optional[_FragmentStreamer] = None
        self._generate: Optional[_ChunkedGenerate] = None
        # The diarizer's session state.
        self._audio = np.zeros(0, dtype=np.float32)  # the session's audio the diarizer still needs
        self._audio_start = 0  # the sample _audio starts at
        self._diar_chunks = 0  # chunks the diarizer has scored
        self._diar_frames = 0  # frames (of the diarizer's output) it has scored
        self._speaker_cache = None  # its streaming state

    @property
    def chunk_seconds(self) -> float:
        """Length of the audio chunks the model decodes at a time."""
        return self._processor.num_samples_per_audio_chunk / self.sampling_rate

    @property
    def streaming_latency_ms(self) -> int:
        """Model-side streaming latency in milliseconds."""
        return self._processor.streaming_latency_ms

    @property
    def token_seconds(self) -> float:
        """Length of the ASR's encoder frames, the resolution of the fragments' stamps with diarize."""
        config = self._model.config
        return self._processor.feature_extractor.hop_length / self.sampling_rate * config.encoder_config.subsampling_factor

    @property
    def diarization_latency_ms(self) -> int:
        """Audio the diarizer waits for before scoring a chunk, in milliseconds (with diarize)."""
        return self._diar_processor.streaming_latency_ms

    def chunk_span(self, index: int) -> tuple[int, int]:
        """The samples [begin, end) of the session's audio that chunk index (from 0) covers.

        A chunk after the first starts n_fft // 2 samples before its first mel frame, whose
        window reaches back that far, so it overlaps the chunk before it."""
        processor = self._processor
        if index == 0:
            return 0, processor.num_samples_first_audio_chunk
        extractor = processor.feature_extractor
        start = self._mel_frames(index) * extractor.hop_length - extractor.n_fft // 2
        return max(start, 0), start + processor.num_samples_per_audio_chunk

    def _mel_frames(self, chunks: int) -> int:
        """Mel frames fed to the model once it has been fed chunks chunks."""
        processor = self._processor
        if chunks == 0:
            return 0
        return processor.num_mel_frames_first_audio_chunk + (chunks - 1) * processor.num_mel_frames_per_audio_chunk

    def start(self) -> None:
        self.stop()
        self._started = True
        self._streamer = self._make_streamer()

    def _make_streamer(self) -> _FragmentStreamer:
        """The session's streamer: with diarize, fragments stamped with when their first token was
        said; without, with the end of the audio fed so far."""
        if self.diarize:
            config = self._model.config
            return _TokenTimedStreamer(self._processor.tokenizer, config.blank_token_id, self.token_seconds,
                                       getattr(self._model, "max_symbols_per_step", config.max_symbols_per_step))
        return _FragmentStreamer(self._processor.tokenizer, lambda: self._audio_end / self.sampling_rate)

    def predict(self, inputs: dict) -> dict[str, Any]:
        if not self._started:
            raise RuntimeError("Nemotron.predict() before start()")
        samples = np.asarray(inputs["samples"], dtype=np.float32)
        final = bool(inputs.get("final"))
        begin, end = self.chunk_span(self._chunks_idx)
        if len(samples) > end - begin or (not final and len(samples) != end - begin):
            raise ValueError(f"chunk {self._chunks_idx} is {end - begin} samples, not {len(samples)}"
                             + (" (or fewer, with final)" if final else ""))
        if final:
            # Fed only if it reaches past the mel frames already decoded.
            decoded = self._mel_frames(self._chunks_idx) * self._processor.feature_extractor.hop_length
            if begin + len(samples) > decoded:
                self._feed(samples, begin, end)
            generate, self._generate = self._generate, None
            if generate is not None:
                generate.end(timeout=self._end_timeout)
        else:
            self._feed(samples, begin, end)
        assert self._streamer is not None  # made by start()
        outputs = {"fragments": self._streamer.take(), "seconds": self._audio_end / self.sampling_rate}
        if self.diarize:
            outputs["turns"] = self._diarize(samples, begin, final)
        return outputs

    def stop(self) -> None:
        """Ends the session's decoding (dropping what it hasn't output) and releases its state."""
        generate = self._generate
        self._reset()
        if generate is not None:
            try:
                generate.end(timeout=5)
            except Exception:
                pass  # the session is over: its outputs are no longer wanted

    def _feed(self, samples: np.ndarray, begin: int, end: int) -> None:
        """Feeds samples, the session's audio from begin, as the chunk [begin, end) (padded with
        silence if fewer) and waits for it to be decoded."""
        processor = self._processor
        is_first = self._chunks_idx == 0
        features = processor(
            np.pad(samples, (0, end - begin - len(samples))),
            sampling_rate=self.sampling_rate,
            is_streaming=True,
            is_first_audio_chunk=is_first,
            language=self.language,
            return_tensors="pt",
        ).to(self._model.device, dtype=self._model.dtype)
        self._audio_end = begin + len(samples)
        if is_first:
            self._generate = _ChunkedGenerate(self._model, {**features, "streamer": self._streamer})
            self._generate.feed(features["input_features"][:, : processor.num_mel_frames_first_audio_chunk, :])
        else:
            assert self._generate is not None  # started by the first chunk
            self._generate.feed(features["input_features"])
        self._chunks_idx += 1

    def _diarize(self, samples: np.ndarray, begin: int, final: bool) -> list[dict]:
        """Adds samples, the session's audio from begin, and scores the diarizer's chunks it
        completes (and with final, the rest). Returns the turns of the audio scored."""
        received = self._audio_start + len(self._audio)
        if begin > received:
            raise ValueError(f"the audio from sample {begin} doesn't follow the {received} received")
        self._audio = np.concatenate([self._audio, samples[received - begin:]])
        received = self._audio_start + len(self._audio)

        processor = self._diar_processor
        turns = []
        while True:
            start, size = self._diar_chunk(self._diar_chunks)
            if start + size > received:
                break
            turns += self._score(self._diar_audio(start, start + size), last=False)
            self._diar_chunks += 1
            # Later chunks start after this one's first frames: the audio before is no longer needed.
            keep = processor.audio_chunk_start(self._diar_chunks * processor.num_mel_frames_per_step)
            self._audio = self._audio[keep - self._audio_start:]
            self._audio_start = keep
        if final and received > 0:
            start, _ = self._diar_chunk(self._diar_chunks)
            audio = self._diar_audio(start, received)
            # The extractor's windows need n_fft samples (turns are cut at the audio's end).
            audio = np.pad(audio, (0, max(processor.feature_extractor.n_fft - len(audio), 0)))
            turns += self._score(audio, last=True)
            self._diar_chunks += 1
        return self._merge_turns(turns)

    def _diar_chunk(self, index: int) -> tuple[int, int]:
        """The first sample and the length of the diarizer's chunk index (from 0)."""
        processor = self._diar_processor
        if index == 0:
            return 0, processor.num_samples_first_audio_chunk
        return processor.audio_chunk_start(index * processor.num_mel_frames_per_step), processor.num_samples_per_audio_chunk

    def _diar_audio(self, start: int, end: int) -> np.ndarray:
        return self._audio[start - self._audio_start : end - self._audio_start]

    def _score(self, audio: np.ndarray, last: bool) -> list[dict]:
        """Runs the diarizer on its next chunk; returns the turns of the frames it scored."""
        first = self._diar_chunks == 0
        inputs = self._diar_processor(audio, sampling_rate=self.sampling_rate, is_streaming=True,
                                      is_first_audio_chunk=first, is_last_audio_chunk=last, return_tensors="pt")
        probabilities = self._diar_forward(inputs)
        frame_seconds = self._diar_processor.feature_extractor.hop_length / self.sampling_rate
        offset = self._diar_frames
        self._diar_frames += len(probabilities)
        end = None
        if last:  # the end is padded: no turn goes past the audio
            end = (self._audio_start + len(self._audio)) / self.sampling_rate
        return self._turns(probabilities, self.speaker_threshold, offset, frame_seconds, end)

    def _diar_forward(self, inputs: Any) -> np.ndarray:
        """The diarizer's speaker probabilities for a chunk's processor outputs, (frames, speakers)."""
        import torch

        inputs = inputs.to(self._diarizer.device, dtype=self._diarizer.dtype)
        with torch.inference_mode():
            # With no speaker cache and no look-ahead (audio shorter than a chunk), the offline mode.
            outputs = self._diarizer(**inputs, speaker_cache=self._speaker_cache)
        self._speaker_cache = outputs.speaker_cache
        return outputs.logits[0].float().sigmoid().cpu().numpy()

    @staticmethod
    def _turns(probabilities: np.ndarray, threshold: float, offset: int, frame_seconds: float,
               end: Optional[float] = None) -> list[dict]:
        """The runs of frames with the same speaker, the most likely of those above threshold (or
        None), the first frame being offset; times in seconds, cut at end."""
        active = probabilities > threshold
        labels = np.where(active.any(axis=1), probabilities.argmax(axis=1), -1)
        turns = []
        i = 0
        while i < len(labels):
            j = i + 1
            while j < len(labels) and labels[j] == labels[i]:
                j += 1
            start, stop = (offset + i) * frame_seconds, (offset + j) * frame_seconds
            if end is not None:
                stop = min(stop, end)
            if stop > start:
                turns.append({"start": round(start, 3), "end": round(stop, 3),
                              "speaker": None if labels[i] < 0 else int(labels[i])})
            i = j
        return turns

    @staticmethod
    def _merge_turns(turns: list[dict]) -> list[dict]:
        """Joins consecutive turns of the same speaker."""
        merged: list[dict] = []
        for turn in turns:
            if merged and merged[-1]["speaker"] == turn["speaker"] and merged[-1]["end"] == turn["start"]:
                merged[-1]["end"] = turn["end"]
            else:
                merged.append(dict(turn))
        return merged

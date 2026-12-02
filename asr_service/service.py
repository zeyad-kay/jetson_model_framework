import json
from pathlib import Path
from typing import Any, Optional

from asr_service.reader import PcmReader
from asr_service.config import Config
from asr_service.model import Nemotron
from asr_service.segments import SegmentTracker, SpeakerSegmentTracker
from common.log import get_logger
from common.service import WorkerService

log = get_logger(__name__)


class ASRService(WorkerService):
    """Transcribes each session's audio as it is recorded.

    Works through the sessions the server creates (see WorkerService), in its steps:

    reader   a PcmReader: the next chunk the model decodes (Nemotron.chunk_span) of
             <session>/audio/audio.pcm, once recorded, which the server appends to as the
             session goes on (16-bit mono PCM): {"samples": float32 array, "final": whether
             they are the last, the rest of the audio, fewer than a chunk}.
    predict  the model's predict(): the text fragments (tokens) decoded from it,
             {"fragments": [(text, seconds)], "seconds": the end of the audio decoded}.
             With diarize, the fragments are stamped with when they
             were said, and "turns" is who spoke when in the audio the diarizer scored.
    save     adds the fragments to <session>/transcript/segments.json (only closed
             segments are written): with diarize, a segment holds
             speaker turns until it is segment_min_length long and then ends with the turn
             going on, or at a pause, each word with its speaker (see SpeakerSegmentTracker);
             without, split at sentence ends and pauses (SegmentTracker).
    cleanup  (the base's) stops the model's decoding, calls finalize_outputs, which writes
             the last segment to segments.json, and then marks it
             complete: segments.json.done ({"status": "ok", "failed" or "abandoned"}), even if
             the session failed (its output marker).

    A session an earlier run left unfinished (it crashed, or was shut down) carries on from
    the end of the last segment it wrote (resume()): segments.json keeps those segments, and
    the model decodes the audio from there as a new stream, its times shifted to the
    session's. The words of the segment that was still open are transcribed again. With
    diarize, the diarizer starts over too: it numbers the speakers again from 0 in order of
    first arrival, so a speaker's number may differ from before.

    The session ends once the server marks audio.pcm complete (audio.pcm.done) and the rest
    of the audio is transcribed, or once nothing in the session has changed for
    abandon_timeout seconds without that marker ("abandoned").
    """

    def __init__(self, config: Config):
        super().__init__("asr_service", config.sessions_dir, config.poll_interval, log,
                         status_path=config.status_path, max_session_age=config.max_session_age,
                         abandon_timeout=config.abandon_timeout)
        self.config = config
        # The current session's outputs, set by setup().
        self._tracker: Optional[SegmentTracker | SpeakerSegmentTracker] = None
        # Where an earlier run left off, set by resume(): the segments it wrote, and the sample
        # (and second) of the audio the last one ends at, where the model starts decoding.
        self._resumed: list[dict] = []
        self._start_sample = 0
        self._start_seconds = 0.0

    def load_model(self) -> Nemotron:
        cfg = self.config
        model = Nemotron(sampling_rate=cfg.sampling_rate, language=cfg.language,
                         num_lookahead_tokens=cfg.num_lookahead_tokens, diarize=cfg.diarize,
                         diarization_mode=cfg.diarization_mode)
        if cfg.diarize:
            log.info("model ready: %s (%d Hz, %s, diarization %s: %d ms)", type(model).__name__,
                     model.sampling_rate, model.language, cfg.diarization_mode, model.diarization_latency_ms)
        else:
            log.info("model ready: %s (%d Hz, %s)", type(model).__name__, model.sampling_rate, model.language)
        return model

    def output_path(self, session_dir: Path) -> Path:
        return session_dir / "transcript" / "segments.json"

    def resume(self, session_dir: Path) -> None:
        """Reads the segments an earlier run wrote to segments.json; the model starts decoding
        where the last one ends. Nothing if there are none."""
        self._resumed, self._start_sample, self._start_seconds = [], 0, 0.0
        try:
            segments = json.loads(self.output_path(session_dir).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        if not segments:
            return
        self._resumed = segments
        self._start_sample = round(segments[-1]["end"] * self._model.sampling_rate)
        self._start_seconds = self._start_sample / self._model.sampling_rate
        log.info("resuming after segment %s, from %.3fs", segments[-1]["segment_id"], self._start_seconds)

    def open_reader(self, session_dir: Path) -> PcmReader:
        return PcmReader(session_dir / "audio" / "audio.pcm", self._model.chunk_span, start=self._start_sample)

    def setup(self, session_dir: Path) -> None:
        path = self.output_path(session_dir)
        cfg = self.config
        if cfg.diarize:
            self._tracker = SpeakerSegmentTracker(path, cfg.segment_pause, cfg.segment_min_length,
                                                  self._model.token_seconds, segments=self._resumed,
                                                  start=self._start_seconds)
        else:
            self._tracker = SegmentTracker(path, cfg.segment_pause, cfg.segment_min_length,
                                           self._model.chunk_seconds, segments=self._resumed,
                                           start=self._start_seconds)
        log.info("transcribing %s, writing %s", session_dir / "audio" / "audio.pcm", self._tracker.path)
        self._model.start()

    def save(self, inputs: dict, outputs: dict[str, Any]) -> None:
        # The model's times count from where it started decoding: shifted to the session's.
        offset = self._start_seconds
        tracker = self._tracker
        assert tracker is not None  # set by setup()
        for text, seconds in outputs["fragments"]:
            if text:
                log.debug("transcribed at %.2fs: %r", seconds + offset, text)
                tracker.add(text, seconds + offset)
        if "turns" in outputs:
            assert isinstance(tracker, SpeakerSegmentTracker)  # turns come with diarize
            tracker.add_turns([{**turn, "start": turn["start"] + offset, "end": turn["end"] + offset}
                                     for turn in outputs["turns"]])
        tracker.tick(outputs["seconds"] + offset)

    def finalize_outputs(self) -> None:
        tracker = self._tracker
        self._tracker = None
        if tracker is not None:
            # Writes the last segment, even after a failure. Before the output marker, so the
            # extraction service sees every segment before segments.json.done.
            tracker.close()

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

    def open_reader(self, session_dir: Path) -> PcmReader:
        return PcmReader(session_dir / "audio" / "audio.pcm", self._model.chunk_span)

    def setup(self, session_dir: Path) -> None:
        transcript_dir = session_dir / "transcript"
        cfg = self.config
        if cfg.diarize:
            self._tracker = SpeakerSegmentTracker(transcript_dir / "segments.json", cfg.segment_pause,
                                                  cfg.segment_min_length, self._model.token_seconds)
        else:
            self._tracker = SegmentTracker(transcript_dir / "segments.json", cfg.segment_pause,
                                           cfg.segment_min_length, self._model.chunk_seconds)
        log.info("transcribing %s, writing %s", session_dir / "audio" / "audio.pcm", self._tracker.path)
        self._model.start()

    def save(self, inputs: dict, outputs: dict[str, Any]) -> None:
        for text, seconds in outputs["fragments"]:
            if text:
                log.debug("transcribed at %.2fs: %r", seconds, text)
                self._tracker.add(text, seconds)
        if "turns" in outputs:
            self._tracker.add_turns(outputs["turns"])
        self._tracker.tick(outputs["seconds"])

    def finalize_outputs(self) -> None:
        tracker = self._tracker
        self._tracker = None
        if tracker is not None:
            # Writes the last segment, even after a failure. Before the output marker, so the
            # extraction service sees every segment before segments.json.done.
            tracker.close()

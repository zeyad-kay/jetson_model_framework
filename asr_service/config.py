from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from common.config import env_getter, parse_bool, service_settings, shared_paths



@dataclass(frozen=True)
class Config:
    # Root of the shared sessions volume; each session is <sessions_dir>/<session_id>/.
    sessions_dir: str = "/sessions"
    # Where the service writes its heartbeat, which the server reads.
    status_path: Optional[str] = "/run/status/asr_service.json"
    # Sessions created longer ago than this (seconds) are never picked up.
    max_session_age: float = 24 * 3600
    # Seconds without a new input or any change in a session's directory, while its input isn't
    # marked complete, before the service gives up on it.
    abandon_timeout: float = 1800.0
    sampling_rate: int = 16000
    # Transcription language passed to the model.
    language: str = "en-US"
    # Lookahead tokens of the streaming model (higher = more accurate, more latency).
    num_lookahead_tokens: int = 6
    # Whether to tell who spoke when (nvidia/Nemotron-3-Diarization, see Nemotron): segments
    # then end at speaker turns, each word with its speaker. Without, the transcript alone.
    diarize: bool = True
    # The diarizer's streaming mode: "low_latency" (1.04 s), "very_low_latency" (0.64 s) or
    # "ultra_low_latency" (0.32 s); the lower the latency, the less accurate.
    diarization_mode: str = "low_latency"
    poll_interval: float = 0.05
    # A pause of at least this many seconds of audio ends a transcript segment.
    segment_pause: float = 10.0
    # Seconds of audio a transcript segment holds before it can close: with diarize, it then
    # closes once the speaker talking finishes their turn (a segment may hold several speakers);
    # without, at the next sentence end.
    segment_min_length: float = 30.0
    log_level: str = "INFO"
    log_file: Optional[str] = None

    @classmethod
    def load(cls, env_file: Optional[Union[str, Path]] = None) -> "Config":
        """Loads settings from a .env file, overridden by real environment variables.

        The file is `env_file`, else $ENV_FILE, else ./.env. A missing
        file is fine (defaults and the environment are used). The directories (SESSIONS_DIR, LOGS_DIR, STATUS_DIR), LOG_LEVEL
        and SAMPLING_RATE are shared; the rest are ASR_-prefixed.
        """
        get = env_getter(env_file)
        defaults = cls()

        return cls(
            **service_settings(get, "asr_service", defaults),
            **shared_paths(get, "asr", defaults),
            sampling_rate=get("SAMPLING_RATE", int, defaults.sampling_rate),
            language=get("ASR_LANGUAGE", str, defaults.language),
            num_lookahead_tokens=get("ASR_NUM_LOOKAHEAD_TOKENS", int, defaults.num_lookahead_tokens),
            diarize=get("ASR_DIARIZE", parse_bool, defaults.diarize),
            diarization_mode=get("ASR_DIARIZATION_MODE", str, defaults.diarization_mode),
            poll_interval=get("ASR_POLL_INTERVAL", float, defaults.poll_interval),
            segment_pause=get("ASR_SEGMENT_PAUSE", float, defaults.segment_pause),
            segment_min_length=get("ASR_SEGMENT_MIN_LENGTH", float, defaults.segment_min_length),
        )

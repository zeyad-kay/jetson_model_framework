from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from common.config import env_getter, parse_bool, shared_paths, status_path


@dataclass(frozen=True)
class Config:
    # Where the HTTP API the client uses (server/api.py) listens.
    host: str = "0.0.0.0"
    port: int = 8000
    # The most bytes one audio upload, and one video chunk, may hold.
    upload_max_audio_bytes: int = 2 * 1024 * 1024
    upload_max_video_bytes: int = 128 * 1024 * 1024
    # Heartbeat files of the services that work on every session (the file stem is the name).
    services: tuple[str, ...] = (
        "/run/status/asr_service.json",
        "/run/status/llm_extraction_service.json",
        "/run/status/video_service.json",
    )
    # Root of the shared volume that holds one directory per session.
    sessions_dir: str = "./sessions"
    # Check the services' heartbeats in the background, logging when one goes up or down.
    monitor: bool = True
    # Audio sample rate (Hz) of the recorded PCM; must match the ASR service's sampling rate.
    sampling_rate: int = 16000
    # When the server starts after dying while recording a session, it carries on with it if its
    # recordings changed within this many seconds; 0: never (it is marked aborted). At most
    # SESSION_ABANDON_TIMEOUT, after which the services have given up on the session.
    resume_window: float = 1800.0
    # Seconds between heartbeat checks.
    monitor_interval: float = 20.0
    # A service whose heartbeat is older than this many seconds counts as down.
    status_timeout: float = 15.0
    log_level: str = "INFO"
    log_file: Optional[str] = "server.log"

    @classmethod
    def load(cls, env_file: Optional[Union[str, Path]] = None) -> "Config":
        """Loads settings from a .env file, overridden by real environment variables.

        The file is `env_file`, else $ENV_FILE, else ./.env. A missing
        file is fine (defaults and the environment are used). The directories (SESSIONS_DIR, LOGS_DIR, STATUS_DIR), LOG_LEVEL
        and SAMPLING_RATE are shared; the rest are SERVER_-prefixed.
        """
        get = env_getter(env_file)
        defaults = cls()

        status_dir = get("STATUS_DIR", str, None)
        services = (
            tuple(status_path(status_dir, name) for name in ("asr_service", "llm_extraction_service", "video_service"))
            if status_dir else defaults.services
        )
        return cls(
            **shared_paths(get, "server", defaults),
            services=services,
            host=get("SERVER_HOST", str, defaults.host),
            port=get("SERVER_PORT", int, defaults.port),
            upload_max_audio_bytes=get("SERVER_UPLOAD_MAX_AUDIO_BYTES", int, defaults.upload_max_audio_bytes),
            upload_max_video_bytes=get("SERVER_UPLOAD_MAX_VIDEO_BYTES", int, defaults.upload_max_video_bytes),
            monitor=get("SERVER_MONITOR", parse_bool, defaults.monitor),
            sampling_rate=get("SAMPLING_RATE", int, defaults.sampling_rate),
            resume_window=get("SERVER_RESUME_WINDOW", float, defaults.resume_window),
            monitor_interval=get("SERVER_MONITOR_INTERVAL", float, defaults.monitor_interval),
            status_timeout=get("SERVER_STATUS_TIMEOUT", float, defaults.status_timeout),
        )

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from common.config import env_getter, shared_paths


@dataclass(frozen=True)
class Config:
    # Root of the shared sessions volume; each session is <sessions_dir>/<session_id>/.
    sessions_dir: str = "/sessions"
    # The dashboard (dashboard/, in the cloud) the agent pushes the sessions to.
    dashboard_url: str = "http://127.0.0.1:8080"
    # Seconds between passes over the sessions (a live session's changes reach the dashboard
    # within about this long), and between heartbeats.
    interval: float = 2.0
    heartbeat_interval: float = 10.0
    # A session that is still recording or processing counts as stalled once none of its
    # files has changed for this many seconds.
    live_window: float = 120.0
    # Only sessions at most this many seconds old (by session.json) are pushed; 0 pushes every
    # one, which on first start uploads all their recordings over cellular.
    max_age: float = 86400.0
    # Bytes per request when uploading a recording.
    chunk_size: int = 1 << 20
    # Seconds to wait for the dashboard to connect, or for each read of its reply.
    timeout: float = 30.0
    log_level: str = "INFO"
    log_file: Optional[str] = None

    @classmethod
    def load(cls, env_file: Optional[Union[str, Path]] = None) -> "Config":
        """Loads settings from a .env file, overridden by real environment variables.

        The file is `env_file`, else $ENV_FILE, else ./.env. SESSIONS_DIR, LOGS_DIR and
        LOG_LEVEL are shared; the rest are SYNC_-prefixed.
        """
        get = env_getter(env_file)
        defaults = cls()
        return cls(
            **shared_paths(get, "sync_agent", defaults),
            dashboard_url=get("SYNC_DASHBOARD_URL", str, defaults.dashboard_url),
            interval=get("SYNC_INTERVAL", float, defaults.interval),
            heartbeat_interval=get("SYNC_HEARTBEAT_INTERVAL", float, defaults.heartbeat_interval),
            live_window=get("SYNC_LIVE_WINDOW", float, defaults.live_window),
            max_age=get("SYNC_MAX_AGE", float, defaults.max_age),
            chunk_size=get("SYNC_CHUNK_SIZE", int, defaults.chunk_size),
            timeout=get("SYNC_TIMEOUT", float, defaults.timeout),
        )

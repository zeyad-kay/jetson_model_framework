from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from common.config import env_getter, log_settings


@dataclass(frozen=True)
class Config:
    # Address and port the dashboard (the page, its API and the device's ingest API) is served on.
    host: str = "0.0.0.0"
    port: int = 8080
    # Where it keeps the sessions the Jetson's sync agent pushes (store.py).
    data_dir: str = "/data"
    # A session the device last said was recording or processing shows as offline once the
    # device hasn't been heard from for this many seconds (it sends a heartbeat every 10 s).
    offline_after: float = 30.0
    log_level: str = "INFO"
    log_file: Optional[str] = None

    @classmethod
    def load(cls, env_file: Optional[Union[str, Path]] = None) -> "Config":
        """Loads settings from a .env file, overridden by real environment variables.

        The file is `env_file`, else $ENV_FILE, else ./.env. LOGS_DIR and LOG_LEVEL are
        shared; the rest are DASHBOARD_-prefixed.
        """
        get = env_getter(env_file)
        defaults = cls()
        return cls(
            **log_settings(get, "dashboard", defaults),
            host=get("DASHBOARD_HOST", str, defaults.host),
            port=get("DASHBOARD_PORT", int, defaults.port),
            data_dir=get("DASHBOARD_DATA_DIR", str, defaults.data_dir),
            offline_after=get("DASHBOARD_OFFLINE_AFTER", float, defaults.offline_after),
        )

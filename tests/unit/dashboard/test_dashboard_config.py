"""dashboard/config.py: Config.load() reads the shared .env settings (conftest.py's env_file)."""

from pathlib import Path

from dashboard.config import Config


def test_the_dashboard_loads_the_shared_settings(env_file: Path) -> None:
    config = Config.load(env_file)
    assert config.sessions_dir == "/data/sessions" and config.log_file == "/data/logs/dashboard.log"

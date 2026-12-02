"""sync_agent/config.py: Config.load() reads the shared .env settings (conftest.py's env_file)."""

from pathlib import Path

from sync_agent.config import Config


def test_the_sync_agent_loads_the_shared_settings(env_file: Path) -> None:
    config = Config.load(env_file)
    assert config.sessions_dir == "/data/sessions" and config.log_file == "/data/logs/sync_agent.log"
    assert config.dashboard_url == "http://127.0.0.1:8080" and config.max_age == 86400


def test_the_dashboard_url_is_a_setting(env_file: Path) -> None:
    env_file.write_text(env_file.read_text() + "SYNC_DASHBOARD_URL=https://dashboard.example\nSYNC_MAX_AGE=0\n")
    config = Config.load(env_file)
    assert config.dashboard_url == "https://dashboard.example" and config.max_age == 0

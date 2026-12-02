"""dashboard/config.py: Config.load() reads the shared .env settings (conftest.py's env_file)."""

from pathlib import Path

from dashboard.config import Config


def test_the_dashboard_loads_the_shared_settings(env_file: Path) -> None:
    config = Config.load(env_file)
    assert config.log_file == "/data/logs/dashboard.log" and config.data_dir == "/data"
    assert config.offline_after == 30.0


def test_the_data_dir_is_a_setting(env_file: Path) -> None:
    env_file.write_text(env_file.read_text() + "DASHBOARD_DATA_DIR=/srv/dashboard\n")
    assert Config.load(env_file).data_dir == "/srv/dashboard"

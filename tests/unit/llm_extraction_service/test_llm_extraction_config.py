"""llm_extraction_service/config.py: Config.load() reads the shared .env settings (conftest.py's env_file)."""

from pathlib import Path

from llm_extraction_service.config import Config


def test_a_model_service_writes_its_heartbeat_in_status_dir(env_file: Path) -> None:
    config = Config.load(env_file)
    assert config.sessions_dir == "/data/sessions"
    assert config.log_file == "/data/logs/llm_extraction.log"
    assert config.status_path == "/data/status/llm_extraction_service.json"
    assert (config.max_session_age, config.abandon_timeout) == (60, 120)


def test_without_status_dir_a_model_service_keeps_its_default_heartbeat(tmp_path: Path,
                                                                        no_shared_env: None) -> None:
    config = Config.load(tmp_path / "missing.env")
    assert config.status_path == "/run/status/llm_extraction_service.json"

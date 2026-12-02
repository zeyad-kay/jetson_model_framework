"""server/config.py: Config.load() reads the shared .env settings (conftest.py's env_file), and
the model services' heartbeats in STATUS_DIR."""

from pathlib import Path

from server.config import Config

SERVICES = ("asr_service", "llm_extraction_service", "video_service")


def test_the_server_reads_the_heartbeats_in_status_dir(env_file: Path) -> None:
    config = Config.load(env_file)
    assert config.sessions_dir == "/data/sessions" and config.log_file == "/data/logs/server.log"
    assert config.services == tuple(f"/data/status/{name}.json" for name in SERVICES)

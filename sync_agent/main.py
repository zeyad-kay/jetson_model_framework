import signal
import threading
from pathlib import Path

from common.log import get_logger, setup_logging
from sync_agent.agent import Agent, Exports, run
from sync_agent.cloud import Cloud
from sync_agent.config import Config
from sync_agent.sessions import Sessions

log = get_logger("sync_agent.main")


def main() -> None:
    config = Config.load()
    setup_logging("sync_agent", level=config.log_level, log_file=config.log_file, also_stderr=True)
    sessions = Sessions(Path(config.sessions_dir), config.live_window)
    stop = threading.Event()
    # SIGTERM (docker stop) and Ctrl-C stop both loops after their current request.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    log.info("pushing %s to %s", config.sessions_dir, config.dashboard_url)
    threads = run({
        "snapshots": (Agent(sessions, Cloud(config.dashboard_url, config.timeout), config.max_age,
                            config.heartbeat_interval), config.interval),
        "exports": (Exports(sessions, Cloud(config.dashboard_url, config.timeout), config.max_age,
                            config.chunk_size), config.interval),
    }, stop)
    stop.wait()
    for thread in threads:
        thread.join(config.timeout)
    log.info("sync agent stopped")


if __name__ == "__main__":
    main()

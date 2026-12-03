import signal
import threading

from common.log import get_logger, setup_logging
from server.api import Api
from server.config import Config
from server.listener import Listener
from server.services import WorkerServiceManager
from server.sessions import SessionManager

log = get_logger("server.main")


def main() -> None:
    config = Config.load()
    setup_logging("server", level=config.log_level, log_file=config.log_file)
    log.info("starting server")

    stop_event = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop_event.set()) # type: ignore

    # The model services' heartbeats, the sessions (for those services), and the HTTP API the
    # client uses to run them. Each starts after the ones before it and stops before them.
    services = WorkerServiceManager(config.services, config.status_timeout, config.monitor_interval, config.monitor)
    sessions = SessionManager(config.sessions_dir, config.sampling_rate, services.names, config.resume_window)
    api = Api(sessions, services, config.upload_max_audio_bytes, config.upload_max_video_bytes)
    with services, sessions, Listener(config.host, config.port, api.routes):
        stop_event.wait()

    log.info("server stopped")


if __name__ == "__main__":
    main()

import signal
import threading
from pathlib import Path

from werkzeug.serving import make_server

from common.log import get_logger, setup_logging
from dashboard.app import create_app
from dashboard.config import Config
from dashboard.store import Store

log = get_logger("dashboard.main")


def main() -> None:
    config = Config.load()
    setup_logging("dashboard", level=config.log_level, log_file=config.log_file, also_stderr=True)
    Path(config.data_dir).mkdir(parents=True, exist_ok=True)
    app = create_app(Store(Path(config.data_dir), config.offline_after))
    # Werkzeug's threaded server: a request per thread, so an upload or a download doesn't hold
    # up the page's polls.
    httpd = make_server(config.host, config.port, app, threaded=True)
    # SIGTERM (docker stop) and Ctrl-C stop the server cleanly; shutdown() must come from another thread.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: threading.Thread(target=httpd.shutdown, daemon=True).start())
    log.info("serving %s on http://%s:%d", config.data_dir, config.host, config.port)
    httpd.serve_forever()
    httpd.server_close()
    log.info("dashboard stopped")


if __name__ == "__main__":
    main()

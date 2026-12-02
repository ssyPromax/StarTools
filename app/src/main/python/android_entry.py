"""Android Chaquopy entry point for Star Tools local HTTP server."""
from __future__ import annotations

import os
import socket
import threading
from pathlib import Path

_SERVER = None
_PORT = None
_LOCK = threading.Lock()


def start_server(data_dir: str, preferred_port: int = 8766) -> int:
    global _SERVER, _PORT
    with _LOCK:
        if _SERVER is not None and _PORT is not None:
            return _PORT

        os.environ["STAR_TOOLS_ROOT"] = data_dir
        root = Path(data_dir)
        (root / "output").mkdir(parents=True, exist_ok=True)
        (root / "Image").mkdir(parents=True, exist_ok=True)
        (root / "results").mkdir(parents=True, exist_ok=True)

        import server as star_server

        star_server.ROOT = root
        star_server.WEB_ROOT = root / "web"
        star_server.OUTPUT_DIR = root / "output"
        star_server.IMAGE_DIR = root / "Image"
        star_server.RESULTS_DIR = root / "results"
        star_server.CATEGORY_FILE = star_server.IMAGE_DIR / ".image_catalog.json"

        port = preferred_port
        try:
            httpd = star_server.ThreadingHTTPServer(("127.0.0.1", port), star_server.Handler)
        except OSError:
            httpd = star_server.ThreadingHTTPServer(("127.0.0.1", 0), star_server.Handler)
            port = httpd.server_address[1]

        port = httpd.server_address[1]
        _SERVER = httpd
        _PORT = port

        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        return port

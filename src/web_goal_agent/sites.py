"""Serve the local test sites over HTTP (SPEC.md N5).

The eval suite and the tests only ever browse these static pages, served
from a local folder, so results never depend on the internet or on a
website changing.

The eval serves them on a fixed port: the URL is part of every page the
model reads, so a different port each run would make the prompts, and
so the model's choices, differ between otherwise identical runs. Tests
use any free port.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class SitesError(Exception):
    """The test sites can't be served, e.g. because the port is taken."""


class _QuietHandler(SimpleHTTPRequestHandler):
    """Serves files without printing a log line for every request."""

    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextmanager
def serve_directory(directory: Path, port: int = 0) -> Iterator[str]:
    """Serve ``directory`` on 127.0.0.1 and yield its base URL, e.g. http://127.0.0.1:8765.
    Port 0 picks any free port."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Sites folder not found: {directory}")
    handler = partial(_QuietHandler, directory=str(directory))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as error:
        raise SitesError(
            f"Can't serve the test sites on port {port}: {error.strerror}. Stop whatever is "
            "using it, or set [eval] port in agent.toml (0 picks any free port, but then "
            "page URLs, and so the model's prompts, change from run to run)."
        ) from error
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()

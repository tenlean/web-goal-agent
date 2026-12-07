"""Shared fixtures: a local web server for the test pages and a browser.

Tests never touch live websites (SPEC.md N5). Fixture pages live in
``tests/pages`` and are served from a local HTTP server on a free port.
"""

import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from web_goal_agent.browser import Browser
from web_goal_agent.config import BrowserConfig

PAGES_DIR = Path(__file__).parent / "pages"


class QuietHandler(SimpleHTTPRequestHandler):
    """Serves files without printing a log line for every request."""

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture(scope="session")
def pages_url() -> Iterator[str]:
    """Base URL of the local server that serves ``tests/pages``."""
    handler = partial(QuietHandler, directory=str(PAGES_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    """One headless browser shared by all tests.

    Sharing keeps the suite fast, and Playwright's sync API only allows one
    running instance per thread, so tests must not start a second one.
    """
    with Browser(BrowserConfig(timeout_ms=5_000)) as shared_browser:
        yield shared_browser

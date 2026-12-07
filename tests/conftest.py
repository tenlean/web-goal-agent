"""Shared fixtures: a local web server for the test pages and a browser.

Tests never touch live websites (SPEC.md N5). Fixture pages live in
``tests/pages`` and are served from a local HTTP server on a free port.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from web_goal_agent.browser import Browser
from web_goal_agent.config import BrowserConfig
from web_goal_agent.sites import serve_directory

PAGES_DIR = Path(__file__).parent / "pages"


@pytest.fixture(scope="session")
def pages_url() -> Iterator[str]:
    """Base URL of the local server that serves ``tests/pages``."""
    with serve_directory(PAGES_DIR) as base_url:
        yield base_url


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    """One headless browser shared by all tests.

    Sharing keeps the suite fast, and Playwright's sync API only allows one
    running instance per thread, so tests must not start a second one.
    """
    with Browser(BrowserConfig(timeout_ms=5_000)) as shared_browser:
        yield shared_browser

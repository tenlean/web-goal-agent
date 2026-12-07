"""Tests for the Playwright browser wrapper."""

import pytest

from web_goal_agent.browser import Browser, BrowserError
from web_goal_agent.config import BrowserConfig


def test_goto_loads_local_page(browser: Browser, pages_url: str) -> None:
    """The wrapper loads a page and exposes it to the caller."""
    browser.goto(f"{pages_url}/simple.html")
    assert browser.page.title() == "Simple page"


def test_goto_unreachable_url_raises_browser_error(browser: Browser) -> None:
    """A page that can't be loaded raises BrowserError, not a Playwright error."""
    with pytest.raises(BrowserError, match="Could not load"):
        browser.goto("http://127.0.0.1:1/unreachable")


def test_goto_works_after_a_failed_load(browser: Browser, pages_url: str) -> None:
    """A failed load doesn't leave the page in a state that breaks the next goto."""
    with pytest.raises(BrowserError):
        browser.goto("http://127.0.0.1:1/unreachable")
    browser.goto(f"{pages_url}/simple.html")
    assert browser.page.title() == "Simple page"


def test_page_is_unavailable_before_start() -> None:
    """Using the page outside a `with` block raises a clear BrowserError."""
    with pytest.raises(BrowserError, match="not running"):
        _ = Browser(BrowserConfig()).page


def test_close_is_safe_when_never_started() -> None:
    """close() can be called on a browser that was never started."""
    Browser(BrowserConfig()).close()

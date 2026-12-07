"""Tests for capturing a full observation of a page (R1)."""

from pathlib import Path

from web_goal_agent.browser import Browser
from web_goal_agent.config import ObservationConfig
from web_goal_agent.observation.observe import observe

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_observation_has_url_title_and_snapshot(browser: Browser, pages_url: str) -> None:
    """R1.1: an observation records the URL, the title and the numbered snapshot."""
    browser.goto(f"{pages_url}/elements.html")
    observation = observe(browser.page, ObservationConfig())

    assert observation.url == f"{pages_url}/elements.html"
    assert observation.title == "Shop"
    assert observation.snapshot.text.startswith('[1] link "Home"')
    assert observation.snapshot.truncated is False
    assert observation.screenshot_path is None


def test_long_page_respects_configured_budget(browser: Browser, pages_url: str) -> None:
    """R1.2: a long page is truncated to the configured max_chars."""
    browser.goto(f"{pages_url}/long.html")
    observation = observe(browser.page, ObservationConfig(max_chars=500))

    assert observation.snapshot.truncated is True
    assert len(observation.snapshot.text) <= 500
    assert "snapshot truncated" in observation.snapshot.text
    # The full list of nodes is still kept for the trace, only the text is cut.
    assert len(observation.nodes) == 201


def test_screenshot_is_saved(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R1.3: a PNG screenshot is written to the requested path."""
    browser.goto(f"{pages_url}/elements.html")
    screenshot_path = tmp_path / "step-001" / "screenshot.png"
    observation = observe(browser.page, ObservationConfig(), screenshot_path)

    assert observation.screenshot_path == screenshot_path
    assert screenshot_path.read_bytes().startswith(PNG_SIGNATURE)

"""Tests for capturing a full observation of a page (R1)."""

from pathlib import Path

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from web_goal_agent.actions.execute import execute_action
from web_goal_agent.actions.models import SelectAction
from web_goal_agent.browser import Browser
from web_goal_agent.config import ObservationConfig
from web_goal_agent.observation.models import PageNode
from web_goal_agent.observation.observe import MAX_READ_ATTEMPTS, observe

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


def test_failed_screenshot_does_not_stop_the_observation(
    browser: Browser, pages_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1.3: a screenshot that times out leaves the step without one; the page is still read."""
    browser.goto(f"{pages_url}/elements.html")

    def timed_out(**kwargs: object) -> bytes:
        raise PlaywrightTimeoutError("Page.screenshot: Timeout 15000ms exceeded.")

    monkeypatch.setattr(browser.page, "screenshot", timed_out)
    observation = observe(browser.page, ObservationConfig(), tmp_path / "step-001.png")
    assert observation.screenshot_path is None
    assert "[1]" in observation.snapshot.text


def test_observe_waits_out_a_navigation_started_by_an_action(
    browser: Browser, pages_url: str
) -> None:
    """R1.1: if an action makes the page navigate a moment later (here, a dropdown whose
    change handler sets location.href), observe reads the new page instead of crashing."""
    browser.goto(f"{pages_url}/navigating-select.html")
    nodes = observe(browser.page, ObservationConfig()).nodes
    select_id = next(node.agent_id for node in nodes if node.role == "combobox")
    assert select_id is not None
    execute_action(browser, SelectAction(element_id=select_id, option="Simple page"))

    observation = observe(browser.page, ObservationConfig())

    assert observation.url == f"{pages_url}/simple.html"
    assert observation.title == "Simple page"


def test_observe_reraises_errors_that_are_not_navigation(
    browser: Browser, pages_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1.1: only "page navigated away" errors are retried; anything else surfaces."""
    calls = 0

    def broken(page: object) -> list[PageNode]:
        nonlocal calls
        calls += 1
        raise PlaywrightError("Target crashed")

    monkeypatch.setattr("web_goal_agent.observation.observe.read_page_nodes", broken)
    browser.goto(f"{pages_url}/simple.html")
    with pytest.raises(PlaywrightError, match="Target crashed"):
        observe(browser.page, ObservationConfig())
    assert calls == 1


def test_observe_gives_up_on_a_page_that_never_settles(
    browser: Browser, pages_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1.1: a page that keeps navigating is retried a fixed number of times, then fails."""
    calls = 0

    def always_navigating(page: object) -> list[PageNode]:
        nonlocal calls
        calls += 1
        raise PlaywrightError(
            "Execution context was destroyed, most likely because of a navigation"
        )

    monkeypatch.setattr("web_goal_agent.observation.observe.read_page_nodes", always_navigating)
    browser.goto(f"{pages_url}/simple.html")
    with pytest.raises(PlaywrightError):
        observe(browser.page, ObservationConfig())
    assert calls == MAX_READ_ATTEMPTS

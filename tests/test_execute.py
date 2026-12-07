"""Tests for running actions in a real browser (R2.3)."""

from collections.abc import Callable

import pytest

from web_goal_agent.actions.execute import execute_action
from web_goal_agent.actions.models import (
    ActionError,
    BackAction,
    ClickAction,
    NavigateAction,
    ScrollAction,
    SelectAction,
    TypeAction,
)
from web_goal_agent.browser import Browser
from web_goal_agent.observation.accessibility import read_page_nodes
from web_goal_agent.observation.models import PageNode


@pytest.fixture
def open_actions_page(browser: Browser, pages_url: str) -> Callable[[], dict[str, int]]:
    """Load the playground page and return a function mapping element names to IDs."""

    def load() -> dict[str, int]:
        browser.goto(f"{pages_url}/actions.html")
        return ids_by_name(read_page_nodes(browser.page))

    return load


def ids_by_name(nodes: list[PageNode]) -> dict[str, int]:
    return {node.name: node.agent_id for node in nodes if node.agent_id is not None}


def test_click_runs_the_button(
    browser: Browser, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: a successful click returns ok and changes the page."""
    ids = open_actions_page()
    result = execute_action(browser, ClickAction(element_id=ids["Count"]))
    assert result.ok
    assert browser.page.inner_text("#clicks") == "1"


def test_click_on_link_waits_for_new_page(
    browser: Browser, pages_url: str, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: clicking a link leaves the browser on the loaded target page."""
    ids = open_actions_page()
    result = execute_action(browser, ClickAction(element_id=ids["Go to simple page"]))
    assert result.ok
    assert browser.page.url == f"{pages_url}/simple.html"
    assert browser.page.title() == "Simple page"


def test_type_with_submit_presses_enter(
    browser: Browser, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: `type` replaces the field's text and `submit` presses Enter."""
    ids = open_actions_page()
    result = execute_action(browser, TypeAction(element_id=ids["Search"], text="mugs", submit=True))
    assert result.ok
    assert browser.page.inner_text("#searched") == "mugs"


def test_select_chooses_option(
    browser: Browser, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: `select` picks the option by its visible text."""
    ids = open_actions_page()
    result = execute_action(browser, SelectAction(element_id=ids["Colour"], option="Blue"))
    assert result.ok
    assert browser.page.input_value("#colour") == "Blue"


def test_scroll_moves_the_page(
    browser: Browser, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: scrolling down moves the page, and scrolling up past the top says so."""
    open_actions_page()
    assert execute_action(browser, ScrollAction(direction="down")).ok
    assert browser.page.evaluate("window.scrollY") > 0

    execute_action(browser, ScrollAction(direction="up"))
    at_top = execute_action(browser, ScrollAction(direction="up"))
    assert at_top.ok
    assert "already at the end" in at_top.message


def test_back_returns_to_previous_page(
    browser: Browser, pages_url: str, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: `back` goes to the previous page in history."""
    open_actions_page()
    execute_action(browser, NavigateAction(url=f"{pages_url}/simple.html"))
    result = execute_action(browser, BackAction())
    assert result.ok
    assert browser.page.url == f"{pages_url}/actions.html"


def test_navigate_failure_is_typed(browser: Browser) -> None:
    """R2.3: a page that won't load is a `navigation_failed` result, not an exception."""
    result = execute_action(browser, NavigateAction(url="http://127.0.0.1:1/"))
    assert not result.ok
    assert result.error is ActionError.NAVIGATION_FAILED


def test_element_gone_since_snapshot_is_typed(
    browser: Browser, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: if the element disappeared after the snapshot, the result is `element_not_found`."""
    ids = open_actions_page()
    browser.page.evaluate("document.querySelector('form').remove()")
    result = execute_action(browser, TypeAction(element_id=ids["Search"], text="x", submit=False))
    assert result.error is ActionError.ELEMENT_NOT_FOUND


def test_disabled_button_fails_fast(
    browser: Browser, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: clicking a disabled button is `not_interactable` straight away, without waiting."""
    ids = open_actions_page()
    result = execute_action(browser, ClickAction(element_id=ids["Unavailable"]))
    assert result.error is ActionError.NOT_INTERACTABLE
    assert result.message == f"Element [{ids['Unavailable']}] is disabled."


def test_element_that_never_becomes_clickable_times_out(
    browser: Browser, open_actions_page: Callable[[], dict[str, int]]
) -> None:
    """R2.3: an element hidden after the snapshot gives a `timeout` result."""
    ids = open_actions_page()
    browser.page.evaluate("document.querySelector('button').style.display = 'none'")
    browser.page.set_default_timeout(500)
    try:
        result = execute_action(browser, ClickAction(element_id=ids["Count"]))
    finally:
        browser.page.set_default_timeout(5_000)
    assert result.error is ActionError.TIMEOUT

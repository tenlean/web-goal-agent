"""Capture one observation of the current page (SPEC.md R1)."""

from contextlib import suppress
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page

from web_goal_agent.config import ObservationConfig
from web_goal_agent.observation.accessibility import read_page_nodes
from web_goal_agent.observation.models import Observation, PageNode
from web_goal_agent.observation.render import render_snapshot

# How many times to try reading a page that keeps navigating away mid-read.
MAX_READ_ATTEMPTS = 3

# Errors Chromium raises when the page navigates while we're reading it.
_NAVIGATED_AWAY_MESSAGES = (
    "Execution context was destroyed",
    "Cannot find context with specified id",
    "No node with given id found",
    "Could not find node with given id",
)


def observe(
    page: Page, config: ObservationConfig, screenshot_path: Path | None = None
) -> Observation:
    """Read the page's URL, title and numbered snapshot.

    If ``screenshot_path`` is given, a screenshot of the visible part of
    the page is saved there too (parent folders are created as needed).
    The screenshot is only for the trace, so if taking it fails (e.g. it
    times out), the observation has none and the run carries on.
    """
    nodes = _read_nodes_once_settled(page)
    if screenshot_path is not None:
        screenshot_path = _save_screenshot(page, screenshot_path)
    return Observation(
        url=page.url,
        title=page.title(),
        nodes=tuple(nodes),
        snapshot=render_snapshot(nodes, config.max_chars),
        screenshot_path=screenshot_path,
    )


def _save_screenshot(page: Page, path: Path) -> Path | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        page.screenshot(path=path)
    except PlaywrightError:
        return None
    return path


def _read_nodes_once_settled(page: Page) -> list[PageNode]:
    """Read the page, starting again if it navigates away mid-read.

    Some actions start a navigation a moment after they return, e.g. a
    dropdown whose change handler sets ``location.href``. The old page is
    already loaded, so waiting for "load" doesn't help; the navigation
    only shows up when it destroys the page we're reading. We then wait
    for the new page and read that instead.
    """
    for attempt in range(1, MAX_READ_ATTEMPTS + 1):
        try:
            return read_page_nodes(page)
        except PlaywrightError as error:
            if attempt == MAX_READ_ATTEMPTS or not _navigated_away(error):
                raise
            with suppress(PlaywrightError):
                page.wait_for_load_state("load")
    raise AssertionError("unreachable")  # the loop always returns or raises


def _navigated_away(error: PlaywrightError) -> bool:
    return any(message in error.message for message in _NAVIGATED_AWAY_MESSAGES)

"""Capture one observation of the current page (SPEC.md R1)."""

from pathlib import Path

from playwright.sync_api import Page

from web_goal_agent.config import ObservationConfig
from web_goal_agent.observation.accessibility import read_page_nodes
from web_goal_agent.observation.models import Observation
from web_goal_agent.observation.render import render_snapshot


def observe(
    page: Page, config: ObservationConfig, screenshot_path: Path | None = None
) -> Observation:
    """Read the page's URL, title and numbered snapshot.

    If ``screenshot_path`` is given, a screenshot of the visible part of
    the page is saved there too (parent folders are created as needed).
    """
    nodes = read_page_nodes(page)
    if screenshot_path is not None:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=screenshot_path)
    return Observation(
        url=page.url,
        title=page.title(),
        nodes=tuple(nodes),
        snapshot=render_snapshot(nodes, config.max_chars),
        screenshot_path=screenshot_path,
    )

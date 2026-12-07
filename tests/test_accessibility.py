"""Tests for reading the accessibility tree and numbering elements (R1.1)."""

from typing import Any

import pytest

from web_goal_agent.browser import Browser
from web_goal_agent.observation.accessibility import (
    find_candidates,
    read_page_nodes,
    selector_for,
)
from web_goal_agent.observation.models import PageNode
from web_goal_agent.observation.render import render_nodes


def ax_node(
    node_id: str,
    role: str,
    name: str = "",
    parent: str | None = None,
    children: tuple[str, ...] = (),
    ignored: bool = False,
    backend_id: int | None = None,
) -> dict[str, Any]:
    """Build a node shaped like the ones from `Accessibility.getFullAXTree`."""
    node: dict[str, Any] = {
        "nodeId": node_id,
        "ignored": ignored,
        "role": {"type": "role", "value": role},
        "name": {"type": "computedString", "value": name},
        "childIds": list(children),
    }
    if parent is not None:
        node["parentId"] = parent
    if backend_id is not None:
        node["backendDOMNodeId"] = backend_id
    return node


def roles_and_names(nodes: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(c.node.role, c.node.name) for c in find_candidates(nodes)]


def test_candidates_follow_document_order_not_list_order() -> None:
    """R1.1: nodes come out in tree order even when CDP lists them breadth-first."""
    nodes = [
        ax_node("1", "RootWebArea", children=("2", "4")),
        ax_node("2", "navigation", parent="1", children=("3",)),
        ax_node("4", "button", "Second", parent="1", backend_id=4),
        ax_node("3", "link", "First", parent="2", backend_id=3),
    ]
    assert roles_and_names(nodes) == [("link", "First"), ("button", "Second")]


def test_children_of_ignored_nodes_are_still_visited() -> None:
    """R1.1: an ignored wrapper (e.g. a plain div) doesn't hide its children."""
    nodes = [
        ax_node("1", "RootWebArea", children=("2",)),
        ax_node("2", "none", parent="1", ignored=True, children=("3",)),
        ax_node("3", "button", "Go", parent="2", backend_id=3),
    ]
    assert roles_and_names(nodes) == [("button", "Go")]


def test_text_inside_named_elements_is_not_repeated() -> None:
    """R1.1: a button's or heading's own text isn't listed again as a text line."""
    nodes = [
        ax_node("1", "RootWebArea", children=("2", "4")),
        ax_node("2", "button", "Buy", parent="1", children=("3",), backend_id=2),
        ax_node("3", "StaticText", "Buy", parent="2"),
        ax_node("4", "heading", "Title", parent="1", children=("5",)),
        ax_node("5", "StaticText", "Title", parent="4"),
    ]
    assert roles_and_names(nodes) == [("button", "Buy"), ("heading", "Title")]


def test_adjacent_text_runs_are_merged_and_blank_text_dropped() -> None:
    """R1.1: "Free " + "<b>all</b>" becomes one line; whitespace-only text is skipped."""
    nodes = [
        ax_node("1", "RootWebArea", children=("2", "5")),
        ax_node("2", "paragraph", parent="1", children=("3", "4")),
        ax_node("3", "StaticText", "Free ", parent="2"),
        ax_node("4", "StaticText", "all", parent="2"),
        ax_node("5", "StaticText", "   ", parent="1"),
    ]
    assert roles_and_names(nodes) == [("text", "Free all")]


@pytest.fixture
def element_nodes(browser: Browser, pages_url: str) -> list[PageNode]:
    browser.goto(f"{pages_url}/elements.html")
    return read_page_nodes(browser.page)


def test_snapshot_of_fixture_page(element_nodes: list[PageNode]) -> None:
    """R1.1: the fixture page produces the expected numbered snapshot."""
    assert render_nodes(element_nodes) == "\n".join(
        [
            '[1] link "Home"',
            'heading "Products" level=1',
            'text "Free shipping on all orders."',
            'image "Store logo"',
            '[2] textbox "Search" value="mug"',
            '[3] checkbox "Gift wrap" checked=true',
            '[4] combobox "Size" value="Medium" options=["Small", "Medium", "Large"]',
            '[5] button "Add to cart"',
            '[6] button "Checkout" disabled',
            '[7] button "Custom button"',
        ]
    )


def test_hidden_and_zero_size_elements_get_no_id(element_nodes: list[PageNode]) -> None:
    """R1.1: only visible interactive elements are numbered."""
    names = {node.name for node in element_nodes}
    assert not names & {
        "Hidden by display",
        "Hidden by visibility",
        "Hidden from accessibility",
        "Zero size",
    }


def test_ids_resolve_to_the_right_dom_elements(
    browser: Browser, element_nodes: list[PageNode]
) -> None:
    """R1.1/R2.2: each ID finds exactly the element it was given to."""
    for node in element_nodes:
        if node.agent_id is None:
            continue
        locator = browser.page.locator(selector_for(node.agent_id))
        assert locator.count() == 1
        if node.role in ("button", "link"):
            assert locator.inner_text().strip() == node.name


def test_reading_again_replaces_old_ids(browser: Browser, pages_url: str) -> None:
    """R1.1: IDs from an earlier read don't linger on the page."""
    browser.goto(f"{pages_url}/elements.html")
    read_page_nodes(browser.page)
    browser.page.evaluate("document.querySelector('nav').remove()")
    nodes = read_page_nodes(browser.page)

    interactive = [node for node in nodes if node.is_interactive]
    assert interactive[0] == PageNode(agent_id=1, role="textbox", name="Search", value="mug")
    assert browser.page.locator("[data-agent-id]").count() == len(interactive) == 6
    assert browser.page.locator(selector_for(1)).get_attribute("name") == "q"

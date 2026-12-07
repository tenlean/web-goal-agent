"""Read a page's accessibility tree and number its interactive elements.

Chromium already works out each element's role ("button", "link"...) and
accessible name (the text a screen reader would announce), so we ask it
for the full accessibility tree through the Chrome DevTools Protocol
(CDP) instead of guessing roles from HTML ourselves. See
docs/decisions/001-accessibility-tree-via-cdp.md.

The work happens in two steps:

1. ``find_candidates`` walks the raw tree (pure Python, easy to test) and
   picks the nodes worth showing.
2. ``read_page_nodes`` checks each interactive candidate is really
   visible, numbers it, and writes the number onto the DOM element as a
   ``data-agent-id`` attribute so actions can find it again.
"""

from dataclasses import dataclass
from typing import Any

from playwright.sync_api import CDPSession, Page

from web_goal_agent.observation.models import PageNode

AGENT_ID_ATTRIBUTE = "data-agent-id"

INTERACTIVE_ROLES = frozenset(
    {
        "button",
        "checkbox",
        "combobox",
        "link",
        "listbox",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "radio",
        "searchbox",
        "slider",
        "spinbutton",
        "switch",
        "tab",
        "textbox",
    }
)

# Roles shown as context (without an ID) when they have a name.
CONTEXT_ROLES = frozenset({"heading", "image", "img"})

# Text inside these nodes is already part of their name, or (for labels)
# part of the name of the control they label, so it isn't repeated.
TEXT_ABSORBING_ROLES = INTERACTIVE_ROLES | CONTEXT_ROLES | {"LabelText"}

# Runs in the browser with `this` bound to the element. Returns whether the
# element takes up space on the page, and if so tags it with its ID.
_TAG_IF_VISIBLE_JS = f"""
function (agentId) {{
    const rect = this.getBoundingClientRect();
    const style = window.getComputedStyle(this);
    const visible = rect.width > 0 && rect.height > 0 && style.visibility !== "hidden";
    if (visible) {{
        this.setAttribute("{AGENT_ID_ATTRIBUTE}", String(agentId));
    }}
    return visible;
}}
"""

_CLEAR_TAGS_JS = f"""
() => document.querySelectorAll("[{AGENT_ID_ATTRIBUTE}]")
    .forEach((element) => element.removeAttribute("{AGENT_ID_ATTRIBUTE}"))
"""


@dataclass(frozen=True)
class Candidate:
    """A node picked from the tree, before visibility checks and numbering."""

    node: PageNode
    backend_node_id: int | None
    parent_id: str | None


def selector_for(agent_id: int) -> str:
    """CSS selector for the element tagged with ``agent_id``."""
    return f'[{AGENT_ID_ATTRIBUTE}="{agent_id}"]'


def read_page_nodes(page: Page) -> list[PageNode]:
    """Return the page's snapshot nodes, with interactive ones numbered from 1.

    Numbers are reassigned on every call, so they are only valid for the
    page state they were read from.
    """
    page.evaluate(_CLEAR_TAGS_JS)
    cdp = page.context.new_cdp_session(page)
    try:
        ax_nodes: list[dict[str, Any]] = cdp.send("Accessibility.getFullAXTree")["nodes"]
        return _number_visible(cdp, find_candidates(ax_nodes))
    finally:
        cdp.detach()


def find_candidates(ax_nodes: list[dict[str, Any]]) -> list[Candidate]:
    """Pick the nodes worth showing, in document order.

    ``ax_nodes`` is the flat list returned by ``Accessibility.getFullAXTree``.
    Chromium doesn't return it in document order, so we walk the tree from
    the root through each node's ``childIds``.
    """
    by_id = {node["nodeId"]: node for node in ax_nodes}
    roots = [node for node in ax_nodes if not node.get("parentId")]
    candidates: list[Candidate] = []

    # Depth-first walk with an explicit stack, so deep pages can't hit
    # Python's recursion limit. Each entry: (node id, inside an absorbing node).
    stack: list[tuple[str, bool]] = [(root["nodeId"], False) for root in reversed(roots)]
    while stack:
        node_id, text_absorbed = stack.pop()
        ax_node = by_id.get(node_id)
        if ax_node is None:
            continue

        role = _role(ax_node)
        if not ax_node.get("ignored"):
            candidate = _to_candidate(ax_node, role, by_id, text_absorbed)
            if candidate is not None:
                _append_merging_text(candidates, candidate)
            text_absorbed = text_absorbed or role in TEXT_ABSORBING_ROLES

        for child_id in reversed(ax_node.get("childIds", [])):
            stack.append((child_id, text_absorbed))

    return [
        candidate
        for candidate in candidates
        if candidate.node.role != "text" or candidate.node.name.strip()
    ]


def _to_candidate(
    ax_node: dict[str, Any],
    role: str,
    by_id: dict[str, dict[str, Any]],
    text_absorbed: bool,
) -> Candidate | None:
    name = _name(ax_node)
    backend_node_id = ax_node.get("backendDOMNodeId")
    parent_id = ax_node.get("parentId")

    if role in INTERACTIVE_ROLES and backend_node_id is not None:
        properties = _properties(ax_node)
        node = PageNode(
            # Placeholder; the real number is given once visibility is known.
            agent_id=0,
            role=role,
            name=name,
            value=_value(ax_node),
            checked=_optional_str(properties.get("checked")),
            disabled=bool(properties.get("disabled", False)),
            options=_option_names(ax_node, by_id) if role in ("combobox", "listbox") else (),
        )
        return Candidate(node, backend_node_id, parent_id)

    if role in CONTEXT_ROLES and name and not text_absorbed:
        level = _properties(ax_node).get("level")
        node = PageNode(
            agent_id=None,
            role="image" if role == "img" else role,
            name=name,
            heading_level=int(level) if level is not None else None,
        )
        return Candidate(node, None, parent_id)

    if role == "StaticText" and not text_absorbed:
        return Candidate(PageNode(agent_id=None, role="text", name=name), None, parent_id)

    return None


def _append_merging_text(candidates: list[Candidate], candidate: Candidate) -> None:
    """Append ``candidate``, joining it onto the previous line if both are
    text runs from the same parent (e.g. "Free shipping on " + "all")."""
    previous = candidates[-1] if candidates else None
    if (
        previous is not None
        and previous.node.role == "text"
        and candidate.node.role == "text"
        and previous.parent_id == candidate.parent_id
    ):
        merged_name = previous.node.name + candidate.node.name
        candidates[-1] = Candidate(
            previous.node.model_copy(update={"name": merged_name}), None, previous.parent_id
        )
    else:
        candidates.append(candidate)


def _number_visible(cdp: CDPSession, candidates: list[Candidate]) -> list[PageNode]:
    """Drop interactive candidates that take no space on the page and
    number the rest 1, 2, 3... in document order."""
    nodes: list[PageNode] = []
    next_id = 1
    for candidate in candidates:
        if candidate.backend_node_id is None:
            nodes.append(_normalise_text(candidate.node))
            continue
        if _tag_if_visible(cdp, candidate.backend_node_id, next_id):
            nodes.append(candidate.node.model_copy(update={"agent_id": next_id}))
            next_id += 1
    return nodes


def _tag_if_visible(cdp: CDPSession, backend_node_id: int, agent_id: int) -> bool:
    resolved = cdp.send("DOM.resolveNode", {"backendNodeId": backend_node_id})
    object_id = resolved["object"]["objectId"]
    try:
        result = cdp.send(
            "Runtime.callFunctionOn",
            {
                "objectId": object_id,
                "functionDeclaration": _TAG_IF_VISIBLE_JS,
                "arguments": [{"value": agent_id}],
                "returnByValue": True,
            },
        )
    finally:
        cdp.send("Runtime.releaseObject", {"objectId": object_id})
    return bool(result["result"].get("value", False))


def _normalise_text(node: PageNode) -> PageNode:
    """Collapse runs of whitespace in a context line's text."""
    return node.model_copy(update={"name": " ".join(node.name.split())})


def _option_names(ax_node: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> tuple[str, ...]:
    """Names of all ``option`` descendants of a select or listbox."""
    names: list[str] = []
    stack = list(reversed(ax_node.get("childIds", [])))
    while stack:
        child = by_id.get(stack.pop())
        if child is None:
            continue
        if _role(child) == "option" and _name(child):
            names.append(_name(child))
        stack.extend(reversed(child.get("childIds", [])))
    return tuple(names)


def _role(ax_node: dict[str, Any]) -> str:
    return str(ax_node.get("role", {}).get("value", ""))


def _name(ax_node: dict[str, Any]) -> str:
    return str(ax_node.get("name", {}).get("value", ""))


def _value(ax_node: dict[str, Any]) -> str | None:
    return _optional_str(ax_node.get("value", {}).get("value"))


def _properties(ax_node: dict[str, Any]) -> dict[str, Any]:
    return {
        prop["name"]: prop.get("value", {}).get("value") for prop in ax_node.get("properties", [])
    }


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)

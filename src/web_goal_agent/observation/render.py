"""Render snapshot nodes as compact text for the model (SPEC.md R1.1).

Example output::

    [1] link "Home"
    heading "Products" level=1
    text "Free shipping on all orders."
    [2] textbox "Search" value="mug"
    [3] button "Checkout" disabled
"""

import json

from web_goal_agent.observation.models import PageNode

# Longest name or value shown on one line, so a single huge paragraph
# can't crowd everything else out of the snapshot.
MAX_TEXT_CHARS = 300


def render_nodes(nodes: list[PageNode]) -> str:
    """Render ``nodes`` one per line, in order."""
    return "\n".join(render_node(node) for node in nodes)


def render_node(node: PageNode) -> str:
    """Render a single node as one line of text."""
    parts = [f"[{node.agent_id}] {node.role}" if node.is_interactive else node.role]
    if node.name:
        parts.append(_quote(node.name))
    if node.heading_level is not None:
        parts.append(f"level={node.heading_level}")
    if node.value:
        parts.append(f"value={_quote(node.value)}")
    if node.checked is not None:
        parts.append(f"checked={node.checked}")
    if node.options:
        parts.append("options=[" + ", ".join(_quote(option) for option in node.options) + "]")
    if node.disabled:
        parts.append("disabled")
    return " ".join(parts)


def _quote(text: str) -> str:
    """Wrap ``text`` in double quotes, escaping as JSON and shortening it
    if it's over ``MAX_TEXT_CHARS``."""
    if len(text) > MAX_TEXT_CHARS:
        text = text[: MAX_TEXT_CHARS - 1] + "…"
    return json.dumps(text, ensure_ascii=False)

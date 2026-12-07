"""Render snapshot nodes as compact text for the model (SPEC.md R1.1).

Example output::

    [1] link "Home"
    heading "Products" level=1
    text "Free shipping on all orders."
    [2] textbox "Search" value="mug"
    [3] button "Checkout" disabled
"""

import json

from web_goal_agent.observation.models import PageNode, Snapshot

# Longest name or value shown on one line, so a single huge paragraph
# can't crowd everything else out of the snapshot.
MAX_TEXT_CHARS = 300


def render_snapshot(nodes: list[PageNode], max_chars: int) -> Snapshot:
    """Render ``nodes`` one per line, keeping the text within ``max_chars``.

    Whole lines are kept from the top of the page until the budget runs
    out. If anything is dropped, a closing note says how much, so the
    model knows the page continues.
    """
    lines = [render_node(node) for node in nodes]
    full_text = "\n".join(lines)
    if len(full_text) <= max_chars:
        return Snapshot(text=full_text, truncated=False)

    kept: list[str] = []
    used = 0
    for index, line in enumerate(lines):
        note = _truncation_note(len(lines) - index)
        # +1 for the newline before the line, and room for the note after it.
        if used + len(line) + 1 + len(note) > max_chars:
            break
        kept.append(line)
        used += len(line) + 1

    omitted = len(lines) - len(kept)
    text = "\n".join([*kept, _truncation_note(omitted)])
    return Snapshot(text=text, truncated=True, omitted_lines=omitted)


def render_nodes(nodes: list[PageNode]) -> str:
    """Render ``nodes`` one per line, in order, with no size limit."""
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


def _truncation_note(omitted_lines: int) -> str:
    return f"... (snapshot truncated: {omitted_lines} more lines not shown)"


def _quote(text: str) -> str:
    """Wrap ``text`` in double quotes, escaping as JSON and shortening it
    if it's over ``MAX_TEXT_CHARS``."""
    if len(text) > MAX_TEXT_CHARS:
        text = text[: MAX_TEXT_CHARS - 1] + "…"
    return json.dumps(text, ensure_ascii=False)

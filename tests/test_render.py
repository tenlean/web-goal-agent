"""Tests for rendering snapshot nodes as text (R1.1)."""

from web_goal_agent.observation.models import PageNode
from web_goal_agent.observation.render import (
    MAX_TEXT_CHARS,
    render_node,
    render_nodes,
    render_snapshot,
)


def test_interactive_node_shows_id_role_and_name() -> None:
    """R1.1: interactive elements render as `[id] role "name"`."""
    node = PageNode(agent_id=12, role="button", name="Add to cart")
    assert render_node(node) == '[12] button "Add to cart"'


def test_context_node_has_no_id() -> None:
    """R1.1: headings and text are shown for context but get no ID."""
    assert render_node(PageNode(agent_id=None, role="text", name="Hi")) == 'text "Hi"'
    heading = PageNode(agent_id=None, role="heading", name="Products", heading_level=1)
    assert render_node(heading) == 'heading "Products" level=1'


def test_states_are_rendered() -> None:
    """R1.1: value, checked, options and disabled states are visible to the model."""
    select = PageNode(
        agent_id=4, role="combobox", name="Size", value="M", options=("S", "M"), disabled=True
    )
    assert render_node(select) == '[4] combobox "Size" value="M" options=["S", "M"] disabled'
    checkbox = PageNode(agent_id=5, role="checkbox", name="Gift wrap", checked="true")
    assert render_node(checkbox) == '[5] checkbox "Gift wrap" checked=true'


def test_quotes_in_names_are_escaped() -> None:
    """R1.1: a name containing quotes can't break the line format."""
    node = PageNode(agent_id=1, role="link", name='Say "hi"')
    assert render_node(node) == '[1] link "Say \\"hi\\""'


def test_long_text_is_shortened() -> None:
    """R1.2: one very long text line is cut to MAX_TEXT_CHARS."""
    node = PageNode(agent_id=None, role="text", name="x" * 1000)
    line = render_node(node)
    assert len(line) == len('text ""') + MAX_TEXT_CHARS
    assert line.endswith('…"')


def test_nodes_render_one_per_line() -> None:
    """R1.1: the snapshot is one line per node, in order."""
    nodes = [
        PageNode(agent_id=1, role="link", name="Home"),
        PageNode(agent_id=None, role="text", name="Welcome"),
    ]
    assert render_nodes(nodes) == '[1] link "Home"\ntext "Welcome"'


def many_buttons(count: int) -> list[PageNode]:
    return [PageNode(agent_id=i, role="button", name=f"Button {i}") for i in range(1, count + 1)]


def test_snapshot_within_budget_is_not_truncated() -> None:
    """R1.2: a page that fits the budget is rendered in full, with no note."""
    snapshot = render_snapshot(many_buttons(3), max_chars=1_000)
    assert snapshot.truncated is False
    assert snapshot.omitted_lines == 0
    assert snapshot.text == render_nodes(many_buttons(3))


def test_long_snapshot_is_cut_to_budget_with_note() -> None:
    """R1.2: a long page is cut at a line boundary and ends with a note."""
    snapshot = render_snapshot(many_buttons(100), max_chars=300)
    lines = snapshot.text.splitlines()

    assert snapshot.truncated is True
    assert len(snapshot.text) <= 300
    assert lines[0] == '[1] button "Button 1"'
    assert lines[-1] == f"... (snapshot truncated: {snapshot.omitted_lines} more lines not shown)"
    assert len(lines) - 1 + snapshot.omitted_lines == 100


def test_tiny_budget_still_explains_truncation() -> None:
    """R1.2: even when no line fits, the model is told the page was truncated."""
    snapshot = render_snapshot(many_buttons(5), max_chars=10)
    assert snapshot.truncated is True
    assert snapshot.omitted_lines == 5
    assert "truncated" in snapshot.text

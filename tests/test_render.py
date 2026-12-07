"""Tests for rendering snapshot nodes as text (R1.1)."""

from web_goal_agent.observation.models import PageNode
from web_goal_agent.observation.render import MAX_TEXT_CHARS, render_node, render_nodes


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

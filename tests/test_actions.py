"""Tests for the action models and their tool definitions (R2.1)."""

import pytest

from web_goal_agent.actions.models import ClickAction, FinishAction, ScrollAction, TypeAction
from web_goal_agent.actions.tools import InvalidActionError, action_tools, parse_action


def test_there_is_one_tool_per_action() -> None:
    """R2.1: the model can choose exactly these nine actions."""
    assert [tool.name for tool in action_tools()] == [
        "navigate",
        "click",
        "type",
        "select",
        "scroll",
        "back",
        "extract",
        "finish",
        "give_up",
    ]


def test_tool_schemas_are_strict() -> None:
    """R2.1: every field is required and extra fields are refused, as strict tools need."""
    for tool in action_tools():
        schema = tool.input_schema
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])
        assert "type" not in schema["properties"]
        assert tool.description


def test_type_tool_schema_describes_each_field() -> None:
    """R2.1: the `type` tool takes an element ID, the text, and whether to submit."""
    type_tool = next(tool for tool in action_tools() if tool.name == "type")
    properties = type_tool.input_schema["properties"]
    assert properties["element_id"]["type"] == "integer"
    assert properties["submit"]["type"] == "boolean"
    assert all("description" in field for field in properties.values())


def test_scroll_direction_is_an_enum() -> None:
    """R2.1: scroll only accepts up or down."""
    scroll_tool = next(tool for tool in action_tools() if tool.name == "scroll")
    assert scroll_tool.input_schema["properties"]["direction"]["enum"] == ["up", "down"]


def test_tool_calls_parse_into_actions() -> None:
    """R2.1: a tool call becomes the matching typed action."""
    assert parse_action("click", {"element_id": 5}) == ClickAction(element_id=5)
    assert parse_action("type", {"element_id": 2, "text": "mug", "submit": True}) == TypeAction(
        element_id=2, text="mug", submit=True
    )
    assert parse_action("scroll", {"direction": "down"}) == ScrollAction(direction="down")
    assert parse_action("finish", {"answer": "42"}) == FinishAction(answer="42")


def test_numeric_strings_are_accepted_for_ids() -> None:
    """R2.1: small local models often send "5" instead of 5; that still parses."""
    assert parse_action("click", {"element_id": "5"}) == ClickAction(element_id=5)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("teleport", {}),
        ("click", {}),
        ("click", {"element_id": "five"}),
        ("scroll", {"direction": "sideways"}),
        ("finish", {"answer": "ok", "confidence": 1}),
    ],
)
def test_invalid_tool_calls_are_rejected(name: str, arguments: dict[str, object]) -> None:
    """R2.2: unknown actions, missing or wrong arguments raise InvalidActionError."""
    with pytest.raises(InvalidActionError):
        parse_action(name, arguments)

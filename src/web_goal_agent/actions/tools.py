"""Turn the action models into tool definitions, and tool calls back into actions.

Each action becomes its own tool (``click``, ``type``...), so the model
picks an action by picking a tool. See docs/decisions/003.
"""

from typing import Any

from pydantic import TypeAdapter, ValidationError

from web_goal_agent.actions.models import ALL_ACTION_TYPES, Action
from web_goal_agent.providers.base import ToolSpec

_ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


class InvalidActionError(Exception):
    """Raised when a tool call doesn't describe a valid action."""


def action_tools() -> tuple[ToolSpec, ...]:
    """One tool definition per action, in a fixed order (stable for prompt caching)."""
    return tuple(_tool_for(action_type) for action_type in ALL_ACTION_TYPES)


def parse_action(tool_name: str, arguments: dict[str, Any]) -> Action:
    """Build the action for a tool call, or raise InvalidActionError."""
    try:
        return _ACTION_ADAPTER.validate_python({**arguments, "type": tool_name})
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or 'input'}: {issue['msg']}"
            for issue in error.errors()
        )
        raise InvalidActionError(f"Invalid call to `{tool_name}`: {problems}") from error


def _tool_for(action_type: type[Any]) -> ToolSpec:
    schema = action_type.model_json_schema()
    name = schema["properties"]["type"]["default"]
    properties = {
        field: _without_titles(field_schema)
        for field, field_schema in schema["properties"].items()
        if field != "type"
    }
    return ToolSpec(
        name=name,
        description=(action_type.__doc__ or "").strip(),
        input_schema={
            "type": "object",
            "properties": properties,
            # Strict tool schemas need every field listed as required and no extras.
            "required": list(properties),
            "additionalProperties": False,
        },
    )


def _without_titles(field_schema: dict[str, Any]) -> dict[str, Any]:
    """Drop Pydantic's auto-generated "title" keys; they only add tokens."""
    return {key: value for key, value in field_schema.items() if key != "title"}

"""Tests for checking actions against the current page before running them (R2.2)."""

import pytest

from web_goal_agent.actions.models import (
    Action,
    ActionError,
    BackAction,
    ClickAction,
    NavigateAction,
    SelectAction,
    TypeAction,
)
from web_goal_agent.actions.validate import validate_action
from web_goal_agent.observation.models import Observation, PageNode, Snapshot

OBSERVATION = Observation(
    url="http://127.0.0.1/shop",
    title="Shop",
    nodes=(
        PageNode(agent_id=None, role="heading", name="Shop", heading_level=1),
        PageNode(agent_id=1, role="textbox", name="Search"),
        PageNode(agent_id=2, role="combobox", name="Size", options=("Small", "Large")),
        PageNode(agent_id=3, role="button", name="Buy"),
    ),
    snapshot=Snapshot(text="", truncated=False),
)


@pytest.mark.parametrize(
    "action",
    [
        ClickAction(element_id=3),
        TypeAction(element_id=1, text="mug", submit=True),
        SelectAction(element_id=2, option="Large"),
        NavigateAction(url="https://example.com/a?b=c"),
        BackAction(),
    ],
)
def test_valid_actions_pass(action: Action) -> None:
    """R2.2: actions on elements that exist, and full URLs, are accepted."""
    assert validate_action(action, OBSERVATION) is None


@pytest.mark.parametrize(
    "action",
    [ClickAction(element_id=99), TypeAction(element_id=0, text="x", submit=False)],
)
def test_unknown_element_id_is_rejected(action: ClickAction | TypeAction) -> None:
    """R2.2: an element ID must exist in the current snapshot."""
    result = validate_action(action, OBSERVATION)
    assert result is not None
    assert result.error is ActionError.ELEMENT_NOT_FOUND
    assert result.message == f"There is no element [{action.element_id}] in the current snapshot."


def test_unknown_option_lists_the_real_options() -> None:
    """R2.2: selecting a missing option fails and tells the model what it can pick."""
    result = validate_action(SelectAction(element_id=2, option="Medium"), OBSERVATION)
    assert result is not None
    assert result.error is ActionError.OPTION_NOT_FOUND
    assert '"Small", "Large"' in result.message


def test_select_on_a_non_dropdown_is_rejected() -> None:
    """R2.2: `select` only works on elements that have options."""
    result = validate_action(SelectAction(element_id=3, option="Buy"), OBSERVATION)
    assert result is not None
    assert result.error is ActionError.INVALID_ACTION


@pytest.mark.parametrize("url", ["example.com", "/relative", "javascript:alert(1)", "file:///etc"])
def test_non_http_urls_are_rejected(url: str) -> None:
    """R2.2: navigate needs a full http(s) URL."""
    result = validate_action(NavigateAction(url=url), OBSERVATION)
    assert result is not None
    assert result.error is ActionError.INVALID_URL

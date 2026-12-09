"""Check an action makes sense before running it (SPEC.md R2.2).

Catching a bad element ID or URL here gives the model a precise error
("element 12 is not in the current snapshot") instead of a browser
timeout, and stops it from acting on something it never saw.

The domain allowlist (R5.1) and the safety policy (R5.2) are checked by
the agent loop, which knows the run's allowlist.
"""

from urllib.parse import urlparse

from web_goal_agent.actions.models import (
    Action,
    ActionError,
    ActionResult,
    ClickAction,
    NavigateAction,
    SelectAction,
    TypeAction,
)
from web_goal_agent.observation.models import Observation, PageNode

ALLOWED_URL_SCHEMES = frozenset({"http", "https"})


def validate_action(action: Action, observation: Observation) -> ActionResult | None:
    """Return a failure result if ``action`` can't be run on this page, else None."""
    if isinstance(action, NavigateAction):
        return _validate_url(action.url)
    if isinstance(action, ClickAction | TypeAction | SelectAction):
        node = _find_element(observation, action.element_id)
        if node is None:
            return ActionResult.failure(
                ActionError.ELEMENT_NOT_FOUND,
                f"There is no element [{action.element_id}] in the current snapshot.",
            )
        if isinstance(action, SelectAction):
            return _validate_option(node, action.option)
    return None


def _find_element(observation: Observation, element_id: int) -> PageNode | None:
    return next((node for node in observation.nodes if node.agent_id == element_id), None)


def _validate_option(node: PageNode, option: str) -> ActionResult | None:
    if not node.options:
        return ActionResult.failure(
            ActionError.INVALID_ACTION,
            f"Element [{node.agent_id}] is a {node.role}, not a dropdown with options.",
        )
    if option not in node.options:
        choices = ", ".join(f'"{choice}"' for choice in node.options)
        return ActionResult.failure(
            ActionError.OPTION_NOT_FOUND,
            f'Element [{node.agent_id}] has no option "{option}". Options are: {choices}.',
        )
    return None


def _validate_url(url: str) -> ActionResult | None:
    parsed = urlparse(url)
    if parsed.scheme not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        return ActionResult.failure(
            ActionError.INVALID_URL,
            f'"{url}" is not a full http(s) URL, e.g. https://example.com/page.',
        )
    return None

"""The nine actions the model can choose from, one per step (SPEC.md R2.1).

Each action is a Pydantic model with a ``type`` field naming it, so a
list of steps can hold any mix of actions and still be validated and
saved as JSON. The model sees each action as a separate tool (see
``tools.py``).
"""

import json
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Action(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    def describe(self) -> str:
        """The action as a short call, e.g. `type(element_id=2, text="mug", submit=true)`."""
        arguments = self.model_dump()
        action_name = arguments.pop("type")
        rendered = ", ".join(
            f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in arguments.items()
        )
        return f"{action_name}({rendered})"


class NavigateAction(_Action):
    """Open a URL in the current tab."""

    type: Literal["navigate"] = "navigate"
    url: str = Field(description="Full URL to open, including http:// or https://.")


class ClickAction(_Action):
    """Click an element from the current page snapshot."""

    type: Literal["click"] = "click"
    element_id: int = Field(description="Number of the element in the snapshot, e.g. 5 for [5].")


class TypeAction(_Action):
    """Replace the text in an input field, optionally pressing Enter afterwards."""

    type: Literal["type"] = "type"
    element_id: int = Field(description="Number of the input field in the snapshot.")
    text: str = Field(description="Text to put in the field. Existing text is replaced.")
    submit: bool = Field(description="Press Enter after typing, e.g. to run a search.")


class SelectAction(_Action):
    """Choose an option in a dropdown."""

    type: Literal["select"] = "select"
    element_id: int = Field(description="Number of the dropdown in the snapshot.")
    option: str = Field(description="Exact text of the option to choose, from its options list.")


class ScrollAction(_Action):
    """Scroll the page up or down by most of a screen."""

    type: Literal["scroll"] = "scroll"
    direction: Literal["up", "down"] = Field(description="Which way to scroll.")


class BackAction(_Action):
    """Go back to the previous page, like the browser's back button."""

    type: Literal["back"] = "back"


class ExtractAction(_Action):
    """Save a short note about something on the page that will be needed later."""

    type: Literal["extract"] = "extract"
    note: str = Field(description="The fact to remember, in a sentence or two.")


class FinishAction(_Action):
    """Finish the task with the final answer. It will be checked before it's accepted."""

    type: Literal["finish"] = "finish"
    answer: str = Field(description="The final answer or a short summary of what was done.")


class GiveUpAction(_Action):
    """Stop because the goal can't be achieved, and say why."""

    type: Literal["give_up"] = "give_up"
    reason: str = Field(description="Specific reason the goal can't be completed.")


Action = Annotated[
    NavigateAction
    | ClickAction
    | TypeAction
    | SelectAction
    | ScrollAction
    | BackAction
    | ExtractAction
    | FinishAction
    | GiveUpAction,
    Field(discriminator="type"),
]

# Actions that change the page; the others only affect the agent itself.
BrowserAction = NavigateAction | ClickAction | TypeAction | SelectAction | ScrollAction | BackAction

ALL_ACTION_TYPES: tuple[type[_Action], ...] = (
    NavigateAction,
    ClickAction,
    TypeAction,
    SelectAction,
    ScrollAction,
    BackAction,
    ExtractAction,
    FinishAction,
    GiveUpAction,
)


class ElementBox(BaseModel):
    """Where an element was in the viewport, in CSS pixels (for the replay, R6.2)."""

    model_config = ConfigDict(frozen=True)

    x: float
    y: float
    width: float
    height: float


class ActionError(StrEnum):
    """Why an action didn't work (SPEC.md R2.3)."""

    NO_ACTION = "no_action"
    INVALID_ACTION = "invalid_action"
    ELEMENT_NOT_FOUND = "element_not_found"
    OPTION_NOT_FOUND = "option_not_found"
    INVALID_URL = "invalid_url"
    NOT_INTERACTABLE = "not_interactable"
    TIMEOUT = "timeout"
    NAVIGATION_FAILED = "navigation_failed"
    VERIFICATION_FAILED = "verification_failed"
    BLOCKED = "blocked"
    FORBIDDEN = "forbidden"
    # The run crashed during this step (e.g. the provider failed), so it never finished.
    CRASHED = "crashed"


class ActionResult(BaseModel):
    """The outcome of one action, shown to the model at the next step."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    error: ActionError | None = None
    message: str = ""

    @classmethod
    def success(cls, message: str = "") -> "ActionResult":
        return cls(ok=True, message=message)

    @classmethod
    def failure(cls, error: ActionError, message: str) -> "ActionResult":
        return cls(ok=False, error=error, message=message)

    def describe(self) -> str:
        """One line for the model, e.g. `ok: Clicked [5]` or `element_not_found: ...`."""
        status = "ok" if self.ok else str(self.error)
        return f"{status}: {self.message}" if self.message else status

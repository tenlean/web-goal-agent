"""Typed records of a run: each step, the verification of an answer, and the outcome."""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from web_goal_agent.actions.models import Action, ActionResult
from web_goal_agent.providers.base import ModelCall, TokenUsage


class Outcome(StrEnum):
    """How a run ended. Every run ends with exactly one (SPEC.md R4).

    M2 produces success, gave_up, step_budget and false_success; the
    others are detected in M4 and M5.
    """

    SUCCESS = "success"
    GAVE_UP = "gave_up"
    STUCK_LOOP = "stuck_loop"
    STEP_BUDGET = "step_budget"
    TIME_BUDGET = "time_budget"
    COST_BUDGET = "cost_budget"
    BLOCKED = "blocked"
    POLICY_VIOLATION = "policy_violation"
    NAVIGATION_ERROR = "navigation_error"
    FALSE_SUCCESS = "false_success"


class Verification(BaseModel):
    """The verdict of the separate check on a `finish` answer (SPEC.md R3.3)."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    reason: str
    model_call: ModelCall


class Step(BaseModel):
    """Everything recorded about one step (SPEC.md R6.1, R9.4)."""

    model_config = ConfigDict(frozen=True)

    number: int
    url: str
    title: str
    # Short hash of the URL and full snapshot; equal fingerprints mean the same page state.
    page_fingerprint: str = ""
    action: Action | None
    result: ActionResult
    reasoning: str = ""
    model_call: ModelCall
    verification: Verification | None = None
    screenshot_path: Path | None = None
    duration_ms: int = 0

    @property
    def model_calls(self) -> tuple[ModelCall, ...]:
        """The decision call, plus the verification call if there was one."""
        if self.verification is None:
            return (self.model_call,)
        return (self.model_call, self.verification.model_call)


class RunResult(BaseModel):
    """The outcome of a whole run and every step that led to it."""

    model_config = ConfigDict(frozen=True)

    goal: str
    start_url: str
    outcome: Outcome
    answer: str | None = None
    reason: str = ""
    steps: tuple[Step, ...]
    run_dir: Path

    @property
    def total_tokens(self) -> TokenUsage:
        return sum((call.tokens for step in self.steps for call in step.model_calls), TokenUsage())

    @property
    def total_cost_usd(self) -> float | None:
        """Total cost, or None if any call's cost is unknown."""
        costs = [call.cost_usd for step in self.steps for call in step.model_calls]
        return None if any(cost is None for cost in costs) else sum(c for c in costs if c)

    @property
    def fallback_calls(self) -> int:
        """How many model calls were answered by a fallback model instead of the configured one."""
        return sum(call.fallback_used for step in self.steps for call in step.model_calls)

    @property
    def served_models(self) -> tuple[str, ...]:
        """Every model that actually answered a call in this run, in first-use order."""
        seen = dict.fromkeys(call.served_model for step in self.steps for call in step.model_calls)
        return tuple(seen)

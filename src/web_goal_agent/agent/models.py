"""Typed records of a run: each step, the verification of an answer, and the outcome."""

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from web_goal_agent.actions.models import Action, ActionResult, ElementBox
from web_goal_agent.observation.models import Snapshot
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
    # The page text the model was shown, so a trace can explain its choice (R6.1).
    snapshot: Snapshot | None = None
    action: Action | None
    result: ActionResult
    reasoning: str = ""
    # None when the run stopped before asking the model, e.g. on a blocked page.
    model_call: ModelCall | None = None
    verification: Verification | None = None
    screenshot_path: Path | None = None
    # Where the element the action targeted was in the screenshot, if it had one.
    target_box: ElementBox | None = None
    duration_ms: int = 0

    @property
    def model_calls(self) -> tuple[ModelCall, ...]:
        """The decision call and the verification call, for whichever were made."""
        calls = [self.model_call] if self.model_call is not None else []
        if self.verification is not None:
            calls.append(self.verification.model_call)
        return tuple(calls)


class RunTotals(BaseModel):
    """What a run's steps added up to: model calls, tokens, cost and who answered (R9.4)."""

    model_config = ConfigDict(frozen=True)

    steps: int
    model_calls: int
    tokens: TokenUsage
    # None if any call's cost is unknown.
    cost_usd: float | None
    # Calls answered by a fallback model instead of the configured one.
    fallback_calls: int
    # Every model that actually answered a call, in first-use order.
    served_models: tuple[str, ...]
    # Time spent waiting for model replies, the bulk of a run on a local model.
    model_seconds: float = 0.0

    @classmethod
    def from_steps(cls, steps: Sequence[Step]) -> "RunTotals":
        calls = [call for step in steps for call in step.model_calls]
        costs = [call.cost_usd for call in calls]
        return cls(
            steps=len(steps),
            model_calls=len(calls),
            tokens=sum((call.tokens for call in calls), TokenUsage()),
            cost_usd=None if any(cost is None for cost in costs) else sum(c for c in costs if c),
            fallback_calls=sum(call.fallback_used for call in calls),
            served_models=tuple(dict.fromkeys(call.served_model for call in calls)),
            model_seconds=sum(call.latency_ms for call in calls) / 1000,
        )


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
    def totals(self) -> RunTotals:
        return RunTotals.from_steps(self.steps)

    @property
    def total_tokens(self) -> TokenUsage:
        return self.totals.tokens

    @property
    def total_cost_usd(self) -> float | None:
        """Total cost, or None if any call's cost is unknown."""
        return self.totals.cost_usd

    @property
    def fallback_calls(self) -> int:
        """How many model calls were answered by a fallback model instead of the configured one."""
        return self.totals.fallback_calls

    @property
    def served_models(self) -> tuple[str, ...]:
        """Every model that actually answered a call in this run, in first-use order."""
        return self.totals.served_models

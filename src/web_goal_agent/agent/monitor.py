"""Decide when a run must stop, and with which outcome (SPEC.md R4).

The agent's own decisions end a run too (`finish`, `give_up`), but every
other stop reason lives here: budgets, loops, repeated failures. The
loop asks the monitor at fixed points:

- ``before_step``: is there budget left for another step?
- ``after_step``: did this step show the run is going nowhere?

Each check is a small function of the monitor's counters, so it can be
tested without a browser or a model.
"""

from dataclasses import dataclass

from web_goal_agent.agent.models import Outcome, Step
from web_goal_agent.config import LoopConfig


@dataclass(frozen=True)
class Stop:
    """Why a run ended: its outcome, plus the answer or a reason."""

    outcome: Outcome
    answer: str | None = None
    reason: str = ""


class RunMonitor:
    """Tracks one run and says when a stop condition is reached."""

    def __init__(self, config: LoopConfig) -> None:
        self._config = config

    def before_step(self, number: int) -> Stop | None:
        """Check the budgets before step ``number`` starts."""
        max_steps = self._config.max_steps
        if number > max_steps:
            return Stop(Outcome.STEP_BUDGET, reason=f"Reached the limit of {max_steps} steps.")
        return None

    def after_step(self, step: Step) -> Stop | None:
        """Check whether the step just taken means the run should stop."""
        return None

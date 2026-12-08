"""Decide when a run must stop, and with which outcome (SPEC.md R4).

The agent's own decisions end a run too (`finish`, `give_up`), but every
other stop reason lives here: budgets, loops, repeated failures. The
loop asks the monitor at fixed points:

- ``before_step``: is there budget left for another step?
- ``after_step``: did this step show the run is going nowhere (stuck_loop)?

Each check is a small function of the monitor's counters, so it can be
tested without a browser or a model.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass

from web_goal_agent.agent.models import Outcome, Step
from web_goal_agent.config import LoopConfig
from web_goal_agent.observation.models import Observation
from web_goal_agent.observation.render import render_nodes


@dataclass(frozen=True)
class Stop:
    """Why a run ended: its outcome, plus the answer or a reason."""

    outcome: Outcome
    answer: str | None = None
    reason: str = ""


def page_fingerprint(observation: Observation) -> str:
    """A short hash of the page's URL and full snapshot (not just the truncated text).

    Two observations with the same fingerprint show the same page state.
    """
    content = observation.url + "\n" + render_nodes(list(observation.nodes))
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def action_key(step: Step) -> str:
    """What the model did at a step, as text: the action, or why there wasn't one."""
    if step.action is not None:
        return step.action.describe()
    return f"(no action: {step.result.error})"


class RunMonitor:
    """Tracks one run and says when a stop condition is reached."""

    def __init__(self, config: LoopConfig) -> None:
        self._config = config
        # How often each (page state, action) pair has happened in this run.
        self._seen: Counter[tuple[str, str]] = Counter()

    def before_step(self, number: int) -> Stop | None:
        """Check the budgets before step ``number`` starts."""
        max_steps = self._config.max_steps
        if number > max_steps:
            return Stop(Outcome.STEP_BUDGET, reason=f"Reached the limit of {max_steps} steps.")
        return None

    def after_step(self, step: Step) -> Stop | None:
        """Check whether the step just taken means the run should stop."""
        return self._check_stuck(step)

    def _check_stuck(self, step: Step) -> Stop | None:
        """stuck_loop: the same action on the same page state, ``stuck_repeats`` times.

        Pairs are counted over the whole run, not just in a row, so a cycle
        like A, B, A, B, A is caught as well as A, A, A.
        """
        key = (step.page_fingerprint, action_key(step))
        self._seen[key] += 1
        repeats = self._seen[key]
        if repeats < self._config.stuck_repeats:
            return None
        return Stop(
            Outcome.STUCK_LOOP,
            reason=(
                f"Took the same action, {key[1]}, {repeats} times on the same page "
                f"({step.url}) without the page changing."
            ),
        )

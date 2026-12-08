"""Decide when a run must stop, and with which outcome (SPEC.md R4).

The agent's own decisions end a run too (`finish`, `give_up`), but every
other stop reason lives here: budgets, loops, repeated failures. The
loop asks the monitor at fixed points:

- ``before_step``: is there time and step budget left for another step?
- ``after_step``: did this step use up the cost budget, make too many page
  loads fail in a row (navigation_error), or show the run is going nowhere
  (stuck_loop)?

Budgets are checked between steps, so a run can overshoot by at most the
step in progress: a model call already sent is allowed to finish.

Each check is a small function of the monitor's counters, so it can be
tested without a browser or a model.
"""

import hashlib
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from web_goal_agent.actions.models import ActionError
from web_goal_agent.agent.models import Outcome, Step
from web_goal_agent.config import LoopConfig
from web_goal_agent.observation.models import Observation
from web_goal_agent.observation.render import render_nodes
from web_goal_agent.providers.base import TokenUsage

# Action errors that mean a page failed to load.
NAVIGATION_ERRORS = frozenset({ActionError.NAVIGATION_FAILED, ActionError.TIMEOUT})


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

    def __init__(self, config: LoopConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self._config = config
        self._clock = clock
        self._started = clock()
        # How often each (page state, action) pair has happened in this run.
        self._seen: Counter[tuple[str, str]] = Counter()
        self._tokens = TokenUsage()
        self._cost_usd = 0.0
        self._failed_loads_in_a_row = 0

    def before_step(self, number: int) -> Stop | None:
        """Check the step and time budgets before step ``number`` starts."""
        max_steps = self._config.max_steps
        if number > max_steps:
            return Stop(Outcome.STEP_BUDGET, reason=f"Reached the limit of {max_steps} steps.")
        elapsed = self._clock() - self._started
        limit = self._config.max_seconds
        if elapsed >= limit:
            return Stop(
                Outcome.TIME_BUDGET,
                reason=f"Ran for {elapsed:.0f}s; the time budget is {limit:.0f}s.",
            )
        return None

    def after_step(self, step: Step) -> Stop | None:
        """Check whether the step just taken means the run should stop."""
        return self._check_cost(step) or self._check_navigation(step) or self._check_stuck(step)

    def _check_cost(self, step: Step) -> Stop | None:
        """cost_budget: total dollars or total tokens over their limits.

        Calls with an unknown price (a model missing from [pricing]) add
        nothing to the dollar total, so the token limit is what still
        bounds them; it also bounds free local models.
        """
        for call in step.model_calls:
            self._tokens = self._tokens + call.tokens
            self._cost_usd += call.cost_usd or 0.0
        used_tokens = self._tokens.input_tokens + self._tokens.output_tokens
        if self._cost_usd >= self._config.max_cost_usd:
            return Stop(
                Outcome.COST_BUDGET,
                reason=(
                    f"Spent ${self._cost_usd:.4f}; the cost budget is "
                    f"${self._config.max_cost_usd:.2f}."
                ),
            )
        if used_tokens >= self._config.max_tokens:
            return Stop(
                Outcome.COST_BUDGET,
                reason=(
                    f"Used {used_tokens:,} tokens; the token budget is {self._config.max_tokens:,}."
                ),
            )
        return None

    def _check_navigation(self, step: Step) -> Stop | None:
        """navigation_error: page loads failed or timed out this many times in a row.

        Any other result resets the count, so one flaky load doesn't end a run.
        """
        if step.result.error not in NAVIGATION_ERRORS:
            self._failed_loads_in_a_row = 0
            return None
        self._failed_loads_in_a_row += 1
        if self._failed_loads_in_a_row < self._config.max_navigation_failures:
            return None
        return Stop(
            Outcome.NAVIGATION_ERROR,
            reason=(
                f"{self._failed_loads_in_a_row} page loads failed or timed out in a row. "
                f"Last error: {step.result.message}"
            ),
        )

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

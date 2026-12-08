"""Unit tests for the run monitor's stop conditions (R4), without a browser or model."""

from web_goal_agent.agent.models import Outcome
from web_goal_agent.agent.monitor import RunMonitor, Stop
from web_goal_agent.config import LoopConfig


def test_step_budget_allows_exactly_max_steps() -> None:
    """R4 step_budget: steps 1..max_steps run; the next one is refused."""
    monitor = RunMonitor(LoopConfig(max_steps=3))
    assert [monitor.before_step(n) for n in (1, 2, 3)] == [None, None, None]
    assert monitor.before_step(4) == Stop(
        Outcome.STEP_BUDGET, reason="Reached the limit of 3 steps."
    )

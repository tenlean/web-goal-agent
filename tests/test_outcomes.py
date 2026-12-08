"""Every outcome in SPEC.md R4 has a test that triggers it (the M4 acceptance check).

Each scenario runs the real agent loop in Chromium against a local fixture
page, driven by a scripted fake model. The first test checks the scenario
table covers every Outcome, so adding an outcome without a scenario fails.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tests.fakes import FakeChatModel, tool, verdict
from web_goal_agent.agent.loop import Agent
from web_goal_agent.agent.models import Outcome, RunResult
from web_goal_agent.browser import Browser
from web_goal_agent.config import AgentConfig, LoopConfig
from web_goal_agent.providers.base import ToolCall

COUNT_BUTTON = 2  # on actions.html
DISABLED_BUTTON = 5  # "Unavailable" on actions.html
DEAD_URL = "http://127.0.0.1:1/"


@dataclass(frozen=True)
class Scenario:
    """A start page, scripted model replies and settings that should end in one outcome."""

    start: str
    replies: list[ToolCall | str]
    loop: LoopConfig = field(default_factory=LoopConfig)
    cost_per_call: float = 0.001
    clock: Callable[[], float] | None = None
    reason_contains: str = ""


def slow_clock() -> Callable[[], float]:
    """A clock where every reading is 400 s after the last, as if each step were slow."""
    now = [0.0]

    def read() -> float:
        now[0] += 400
        return now[0]

    return read


SCENARIOS: dict[Outcome, Scenario] = {
    Outcome.SUCCESS: Scenario(
        start="actions.html",
        replies=[
            tool("click", element_id=COUNT_BUTTON),
            tool("finish", answer="Clicked once"),
            verdict(passed=True),
        ],
    ),
    Outcome.GAVE_UP: Scenario(
        start="actions.html",
        replies=[tool("give_up", reason="The page has no such product.")],
        reason_contains="no such product",
    ),
    Outcome.STUCK_LOOP: Scenario(
        start="actions.html",
        replies=[tool("click", element_id=DISABLED_BUTTON)] * 3,
        reason_contains="3 times on the same page",
    ),
    Outcome.STEP_BUDGET: Scenario(
        start="actions.html",
        replies=[tool("scroll", direction="down"), tool("scroll", direction="up")],
        loop=LoopConfig(max_steps=2),
        reason_contains="limit of 2 steps",
    ),
    Outcome.TIME_BUDGET: Scenario(
        start="actions.html",
        replies=[tool("scroll", direction="down"), tool("scroll", direction="up")],
        loop=LoopConfig(max_seconds=1000),
        clock=slow_clock(),
        reason_contains="time budget is 1000s",
    ),
    Outcome.COST_BUDGET: Scenario(
        start="actions.html",
        replies=[tool("scroll", direction="down"), tool("scroll", direction="up")],
        loop=LoopConfig(max_cost_usd=0.50),
        cost_per_call=0.30,
        reason_contains="cost budget is $0.50",
    ),
    Outcome.BLOCKED: Scenario(
        start="login.html",
        replies=[],
        reason_contains="Login wall detected",
    ),
    Outcome.POLICY_VIOLATION: Scenario(
        start="actions.html",
        replies=[tool("navigate", url="https://evil.test/")],
        reason_contains="not on the allowlist",
    ),
    Outcome.NAVIGATION_ERROR: Scenario(
        start="actions.html",
        replies=[tool("navigate", url=DEAD_URL)] * 3,
        reason_contains="3 page loads failed",
    ),
    Outcome.FALSE_SUCCESS: Scenario(
        start="actions.html",
        replies=[
            tool("finish", answer="It is done."),
            verdict(passed=False, reason="Nothing on the page shows it."),
            tool("finish", answer="It is definitely done."),
            verdict(passed=False, reason="Still no evidence."),
        ],
        reason_contains="Still no evidence",
    ),
}


def run_scenario(scenario: Scenario, browser: Browser, pages_url: str, run_dir: Path) -> RunResult:
    model = FakeChatModel(replies=list(scenario.replies), cost_per_call=scenario.cost_per_call)
    config = AgentConfig(agent=scenario.loop)
    browser.new_session()
    agent = Agent(browser, model, config, run_dir, clock=scenario.clock or time.monotonic)
    return agent.run("Test goal", f"{pages_url}/{scenario.start}")


def test_every_outcome_has_a_scenario() -> None:
    """R4/M4: the scenarios below cover every outcome in the spec, and only those."""
    assert set(SCENARIOS) == set(Outcome)
    assert {str(outcome) for outcome in Outcome} == {
        "success",
        "gave_up",
        "stuck_loop",
        "step_budget",
        "time_budget",
        "cost_budget",
        "blocked",
        "policy_violation",
        "navigation_error",
        "false_success",
    }


@pytest.mark.parametrize("outcome", list(SCENARIOS), ids=str)
def test_scenario_ends_with_its_outcome(
    outcome: Outcome, browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4/M4: each scenario ends the run with exactly the outcome it targets, and says why."""
    scenario = SCENARIOS[outcome]
    result = run_scenario(scenario, browser, pages_url, tmp_path)
    assert result.outcome is outcome, result.reason
    assert scenario.reason_contains in result.reason

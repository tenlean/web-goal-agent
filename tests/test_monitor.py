"""Unit tests for the run monitor's stop conditions (R4), without a browser or model."""

from web_goal_agent.actions.models import (
    Action,
    ActionError,
    ActionResult,
    BackAction,
    ClickAction,
    ScrollAction,
)
from web_goal_agent.agent.models import Outcome, Step
from web_goal_agent.agent.monitor import RunMonitor, Stop, page_fingerprint
from web_goal_agent.config import LoopConfig
from web_goal_agent.observation.models import Observation, PageNode, Snapshot
from web_goal_agent.providers.base import ModelCall


def test_step_budget_allows_exactly_max_steps() -> None:
    """R4 step_budget: steps 1..max_steps run; the next one is refused."""
    monitor = RunMonitor(LoopConfig(max_steps=3))
    assert [monitor.before_step(n) for n in (1, 2, 3)] == [None, None, None]
    assert monitor.before_step(4) == Stop(
        Outcome.STEP_BUDGET, reason="Reached the limit of 3 steps."
    )


def step(number: int, page: str, action: Action | None, error: ActionError | None = None) -> Step:
    result = ActionResult.failure(error, "x") if error else ActionResult.success()
    return Step(
        number=number,
        url=f"http://site.test/{page}",
        title=page,
        page_fingerprint=page,
        action=action,
        result=result,
        model_call=ModelCall(provider="fake", requested_model="m", served_model="m"),
    )


def run_steps(monitor: RunMonitor, steps: list[Step]) -> list[Stop | None]:
    return [monitor.after_step(s) for s in steps]


CLICK = ClickAction(element_id=5)
BACK = BackAction()


def test_same_action_on_same_page_three_times_is_stuck() -> None:
    """R4 stuck_loop: the same page state and action repeated N times ends the run."""
    stops = run_steps(RunMonitor(LoopConfig()), [step(n, "form", CLICK) for n in (1, 2, 3)])
    assert stops[:2] == [None, None]
    assert stops[2] == Stop(
        Outcome.STUCK_LOOP,
        reason=(
            "Took the same action, click(element_id=5), 3 times on the same page "
            "(http://site.test/form) without the page changing."
        ),
    )


def test_cycle_between_two_pages_is_stuck() -> None:
    """R4 stuck_loop: A, B, A, B, A is caught, not only identical steps in a row."""
    cycle = [step(1, "a", CLICK), step(2, "b", BACK)] * 2 + [step(5, "a", CLICK)]
    stops = run_steps(RunMonitor(LoopConfig()), cycle)
    assert stops[:4] == [None] * 4
    assert stops[4] is not None and stops[4].outcome is Outcome.STUCK_LOOP


def test_progress_is_not_stuck() -> None:
    """R4 stuck_loop: a different action, or the same action on a changed page, is progress."""
    steps = [
        step(1, "list", CLICK),
        step(2, "list", BACK),
        step(3, "list-page-2", CLICK),
        step(4, "list-page-3", CLICK),
        step(5, "list", ScrollAction(direction="down")),
    ]
    assert run_steps(RunMonitor(LoopConfig()), steps) == [None] * 5


def test_repeated_missing_actions_are_stuck() -> None:
    """R4 stuck_loop: replying without a tool call again and again on one page counts too."""
    steps = [step(n, "home", None, ActionError.NO_ACTION) for n in (1, 2, 3)]
    final = run_steps(RunMonitor(LoopConfig()), steps)[-1]
    assert final is not None and "(no action: no_action)" in final.reason


def test_repeat_threshold_is_configurable() -> None:
    """R4 stuck_loop: N comes from config."""
    monitor = RunMonitor(LoopConfig(stuck_repeats=2))
    assert run_steps(monitor, [step(1, "p", CLICK), step(2, "p", CLICK)])[1] is not None


def test_fingerprint_ignores_snapshot_truncation_but_sees_any_change() -> None:
    """R4 stuck_loop: page state is the URL plus the full snapshot."""
    nodes = (PageNode(agent_id=1, role="button", name="Next"),)
    base = Observation(
        url="http://site.test/a",
        title="A",
        nodes=nodes,
        snapshot=Snapshot(text="short", truncated=True),
    )
    same = base.model_copy(update={"snapshot": Snapshot(text="other", truncated=False)})
    changed_text = base.model_copy(
        update={"nodes": (*nodes, PageNode(agent_id=None, role="text", name="Error!"))}
    )
    changed_url = base.model_copy(update={"url": "http://site.test/b"})
    assert page_fingerprint(base) == page_fingerprint(same)
    assert page_fingerprint(base) != page_fingerprint(changed_text)
    assert page_fingerprint(base) != page_fingerprint(changed_url)

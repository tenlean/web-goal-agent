"""Unit tests for the run monitor's stop conditions (R4), without a browser or model."""

from web_goal_agent.actions.models import (
    Action,
    ActionError,
    ActionResult,
    BackAction,
    ClickAction,
    NavigateAction,
    ScrollAction,
)
from web_goal_agent.agent.models import Outcome, Step, Verification
from web_goal_agent.agent.monitor import RunMonitor, Stop, page_fingerprint
from web_goal_agent.config import LoopConfig
from web_goal_agent.observation.models import Observation, PageNode, Snapshot
from web_goal_agent.providers.base import ModelCall, TokenUsage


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


class FakeClock:
    """A clock the test moves forward by hand."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def priced_step(number: int, cost: float | None, tokens: int = 100) -> Step:
    call = ModelCall(
        provider="fake",
        requested_model="m",
        served_model="m",
        tokens=TokenUsage(input_tokens=tokens),
        cost_usd=cost,
    )
    return step(number, f"page-{number}", CLICK).model_copy(update={"model_call": call})


def test_time_budget_stops_before_the_next_step() -> None:
    """R4 time_budget: once the wall-clock limit is used up, no new step starts."""
    clock = FakeClock()
    monitor = RunMonitor(LoopConfig(max_seconds=60), clock)
    clock.now += 59
    assert monitor.before_step(2) is None
    clock.now += 1
    assert monitor.before_step(3) == Stop(
        Outcome.TIME_BUDGET, reason="Ran for 60s; the time budget is 60s."
    )


def test_dollar_budget_counts_every_call() -> None:
    """R4 cost_budget: dollar cost adds up across steps, including verification calls."""
    monitor = RunMonitor(LoopConfig(max_cost_usd=0.05))
    assert monitor.after_step(priced_step(1, 0.03)) is None
    verified = priced_step(2, 0.01).model_copy(
        update={
            "verification": Verification(
                passed=False, reason="r", model_call=priced_step(2, 0.01).model_call
            )
        }
    )
    stop = monitor.after_step(verified)
    assert stop == Stop(Outcome.COST_BUDGET, reason="Spent $0.0500; the cost budget is $0.05.")


def test_token_budget_bounds_free_and_unpriced_models() -> None:
    """R4 cost_budget: $0 or unknown-cost calls still stop at the token limit."""
    monitor = RunMonitor(LoopConfig(max_tokens=250))
    assert monitor.after_step(priced_step(1, 0.0, tokens=100)) is None
    assert monitor.after_step(priced_step(2, None, tokens=100)) is None
    stop = monitor.after_step(priced_step(3, None, tokens=100))
    assert stop == Stop(Outcome.COST_BUDGET, reason="Used 300 tokens; the token budget is 250.")


def failed_load(number: int, error: ActionError = ActionError.NAVIGATION_FAILED) -> Step:
    return step(number, f"page-{number}", NavigateAction(url=f"http://down.test/{number}"), error)


def test_repeated_load_failures_are_a_navigation_error() -> None:
    """R4 navigation_error: N failed loads or timeouts in a row end the run."""
    monitor = RunMonitor(LoopConfig(max_navigation_failures=3))
    stops = run_steps(
        monitor, [failed_load(1), failed_load(2, ActionError.TIMEOUT), failed_load(3)]
    )
    assert stops[:2] == [None, None]
    assert stops[2] == Stop(
        Outcome.NAVIGATION_ERROR,
        reason="3 page loads failed or timed out in a row. Last error: x",
    )


def test_a_successful_step_resets_the_failure_count() -> None:
    """R4 navigation_error: only failures in a row count; a working step resets them."""
    monitor = RunMonitor(LoopConfig(max_navigation_failures=2))
    steps = [failed_load(1), step(2, "ok", CLICK), failed_load(3), step(4, "ok2", CLICK)]
    assert run_steps(monitor, steps) == [None] * 4

"""Tests for running eval tasks and deciding their outcomes (R7, R4)."""

from pathlib import Path

import pytest

from tests.fakes import FakeChatModel, tool, verdict
from web_goal_agent.agent.models import Outcome
from web_goal_agent.agent.trace import load_trace
from web_goal_agent.browser import Browser
from web_goal_agent.config import AgentConfig, EvalConfig
from web_goal_agent.eval.gpu import parse_line
from web_goal_agent.eval.runner import TaskResult, run_eval, run_task, task_config
from web_goal_agent.eval.tasks import AnswerContains, PageCheck, PageContains, Task
from web_goal_agent.providers.base import ModelMemory, ProviderError, ToolCall

PAGES_DIR = Path(__file__).parent / "pages"
COUNT_BUTTON = 2  # on actions.html; see test_loop.test_snapshot_ids_used_here_are_right

CLICK_TASK = Task(
    name="click-once",
    goal="Click the count button once.",
    start="actions.html",
    success=(PageContains(page_contains=PageCheck(text=("Clicks: 1",))),),
)


def task(name: str, start: str = "actions.html", **fields: object) -> Task:
    return CLICK_TASK.model_copy(update={"name": name, "start": start, **fields})


def run_one(
    browser: Browser, pages_url: str, tmp_path: Path, chosen: Task, replies: list[object]
) -> TaskResult:
    model = FakeChatModel(replies=replies)  # type: ignore[arg-type]
    browser.new_session()
    return run_task(chosen, AgentConfig(), model, browser, pages_url, tmp_path)


def test_verified_answer_and_passing_checks_is_success(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4: success needs a verified finish and every check passing."""
    result = run_one(
        browser,
        pages_url,
        tmp_path,
        CLICK_TASK,
        [tool("click", element_id=COUNT_BUTTON), tool("finish", answer="Clicked"), verdict(True)],
    )
    assert result.outcome is Outcome.SUCCESS
    assert result.succeeded
    assert result.checks[0].passed
    assert result.steps == 2
    assert result.model_calls == 3
    # Three calls at the fake's 5 ms each, for the report's tokens per second.
    assert result.model_seconds == pytest.approx(0.015)


def test_claimed_success_with_failing_check_is_false_success(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4: in eval, an agent success whose check fails becomes false_success."""
    result = run_one(
        browser,
        pages_url,
        tmp_path,
        CLICK_TASK,
        [tool("finish", answer="Clicked"), verdict(True)],
    )
    assert result.agent_outcome is Outcome.SUCCESS
    assert result.outcome is Outcome.FALSE_SUCCESS
    assert (
        result.reason
        == 'Success check failed: final page contains "Clicks: 1" (Missing: "Clicks: 1")'
    )


def test_eval_verdict_is_added_to_the_run_trace(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1/R7.4: the trace shows both the agent's claim and the eval's verdict."""
    run_one(browser, pages_url, tmp_path, CLICK_TASK, [tool("finish", answer="x"), verdict(True)])
    trace = load_trace(tmp_path)
    assert trace.outcome is Outcome.SUCCESS
    assert trace.eval is not None
    assert trace.eval.task == "click-once"
    assert trace.eval.outcome is Outcome.FALSE_SUCCESS
    assert [check.passed for check in trace.eval.checks] == [False]


def test_other_outcomes_are_kept(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R4: gave_up stays gave_up; checks are still recorded for information."""
    result = run_one(
        browser, pages_url, tmp_path, CLICK_TASK, [tool("give_up", reason="Button missing")]
    )
    assert result.outcome is Outcome.GAVE_UP
    assert result.reason == "Button missing"
    assert [check.passed for check in result.checks] == [False]


IMPOSSIBLE_TASK = Task(
    name="impossible",
    goal="Click the purple button.",
    start="actions.html",
    expect=Outcome.GAVE_UP,
)


def test_designed_to_fail_task_that_fails_as_expected(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R7.3/R7.4: a task designed to fail went as planned if it ends with its expected outcome."""
    result = run_one(
        browser, pages_url, tmp_path, IMPOSSIBLE_TASK, [tool("give_up", reason="No such button")]
    )
    assert result.outcome is Outcome.GAVE_UP
    assert result.designed_to_fail
    assert result.went_as_expected
    assert result.checks == ()
    trace = load_trace(tmp_path)
    assert trace.eval is not None
    assert trace.eval.expected is Outcome.GAVE_UP


def test_designed_to_fail_task_that_fails_another_way(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R7.4: ending with a different failure is reported as not going as planned."""
    config_task = IMPOSSIBLE_TASK.model_copy(update={"max_steps": 1})
    result = run_one(
        browser, pages_url, tmp_path, config_task, [tool("click", element_id=COUNT_BUTTON)]
    )
    assert result.outcome is Outcome.STEP_BUDGET
    assert not result.went_as_expected


def test_claimed_success_on_a_designed_to_fail_task_is_false_success(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R7.3/R4: a goal that can't be done can't have been done, whatever the verifier said."""
    result = run_one(
        browser,
        pages_url,
        tmp_path,
        IMPOSSIBLE_TASK,
        [tool("finish", answer="Clicked it"), verdict(True)],
    )
    assert result.agent_outcome is Outcome.SUCCESS
    assert result.outcome is Outcome.FALSE_SUCCESS
    assert result.reason == (
        "Claimed success on a task designed to fail; a correct run ends as gave_up."
    )
    assert not result.went_as_expected


def test_regular_task_goes_as_expected_only_on_success(tmp_path: Path) -> None:
    """R7.4: a regular task went as planned only if it succeeded; an errored run never did."""

    def result(outcome: Outcome | None, expected: Outcome | None = None) -> TaskResult:
        return TaskResult(
            task="t", site="s", goal="g", outcome=outcome, expected=expected, run_dir=tmp_path
        )

    assert result(Outcome.SUCCESS).went_as_expected
    assert not result(Outcome.GAVE_UP).went_as_expected
    assert not result(None, expected=Outcome.BLOCKED).went_as_expected


def test_task_step_budget_overrides_config(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R7.1: a task's max_steps replaces the configured step budget."""
    result = run_one(
        browser,
        pages_url,
        tmp_path,
        task("tight", max_steps=2),
        [tool("scroll", direction="down")] * 2,
    )
    assert result.outcome is Outcome.STEP_BUDGET
    assert result.steps == 2


def test_task_budgets_override_config() -> None:
    """R7.1/R4: a task's time, cost and token budgets replace the configured ones; budgets
    it leaves out keep their configured values."""
    config = task_config(
        AgentConfig(), task("budgeted", max_seconds=60, max_cost_usd=0.10, max_tokens=5_000)
    )
    assert config.agent.max_seconds == 60
    assert config.agent.max_cost_usd == 0.10
    assert config.agent.max_tokens == 5_000
    assert config.agent.max_steps == AgentConfig().agent.max_steps
    assert task_config(AgentConfig(), task("plain")) == AgentConfig()


def test_task_allowlist_overrides_config(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R7.1/R5.1: a task's allowed_domains replace the configured ones for that task."""
    result = run_one(
        browser,
        pages_url,
        tmp_path,
        task("strict", allowed_domains=("127.0.0.1",)),
        [tool("navigate", url="http://localhost/")],
    )
    assert result.outcome is Outcome.POLICY_VIOLATION


def test_answer_checks_use_the_final_answer(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R7.1: answer checks see the agent's final answer."""
    answer_task = task("answer", success=(AnswerContains(answer_contains="zero clicks"),))
    result = run_one(
        browser,
        pages_url,
        tmp_path,
        answer_task,
        [tool("finish", answer="There are ZERO   clicks."), verdict(True)],
    )
    assert result.outcome is Outcome.SUCCESS
    assert result.answer == "There are ZERO   clicks."


def test_unexpected_error_is_recorded_with_its_type(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R7.4: a bug in one task is recorded on that task, labelled as unexpected."""
    result = run_one(browser, pages_url, tmp_path, CLICK_TASK, [RuntimeError("boom")])
    assert result.outcome is None
    assert result.error == "Unexpected RuntimeError: boom"


def test_suite_runs_every_task_in_a_fresh_context_and_survives_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser: Browser
) -> None:
    """R7/N5: tasks run against locally served sites, one task's error doesn't stop the
    suite, and saved state doesn't leak from one task to the next."""
    # run_eval launches its own browser, which can't coexist with the shared test
    # browser in one thread, so it's given the shared one instead.
    monkeypatch.setattr("web_goal_agent.eval.runner.Browser", lambda config: _Borrowed(browser))
    saved_mug = PageContains(page_contains=PageCheck(visit="state.html", text=("Saved: Blue Mug",)))
    nothing_saved = PageContains(
        page_contains=PageCheck(visit="state.html", text=("Saved: nothing",))
    )
    save_task = task("save", start="state.html", success=(saved_mug,))
    leak_check = task("no-leak", start="state.html", success=(nothing_saved,))
    model = FakeChatModel(
        replies=[
            ProviderError("server overloaded"),
            tool("click", element_id=1),  # the Save button on state.html
            tool("finish", answer="Saved"),
            verdict(True),
            tool("finish", answer="Nothing saved"),
            verdict(True),
        ]
    )
    config = AgentConfig(eval=EvalConfig(sites_dir=PAGES_DIR))
    done: list[TaskResult] = []

    readings = iter([(parse_line(f"GPU, {temp}, 1800, 2115, 120, 90, 0x0"),) for temp in (60, 85)])
    result = run_eval(
        [task("broken"), save_task, leak_check],
        config,
        model,
        tmp_path,
        on_task_done=done.append,
        read_gpu=lambda: next(readings),
    )
    # R7.4: the GPU is read once before the first task and once after the last.
    assert [gpu.temperature_c for gpu in (*result.gpu_start, *result.gpu_end)] == [60, 85]

    broken, saved, fresh = result.results
    assert broken.outcome is None
    assert broken.error == "server overloaded"
    assert saved.outcome is Outcome.SUCCESS
    assert fresh.outcome is Outcome.SUCCESS
    assert [r.task for r in done] == ["broken", "save", "no-leak"]
    assert (tmp_path / "save" / "step-001.png").exists()
    assert result.provider == "fake"
    assert result.model == "fake-model"


class _UnloadRecorder(FakeChatModel):
    """Records when the model was unloaded relative to the requests it answered."""

    def __init__(self, replies: list[ToolCall | str | Exception]) -> None:
        super().__init__(replies)
        self.unloaded_after: list[int] = []

    def unload(self) -> None:
        self.unloaded_after.append(len(self.requests))


@pytest.mark.parametrize("unload", [True, False])
def test_eval_unloads_the_model_before_the_first_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser: Browser, unload: bool
) -> None:
    """R7.5: each eval starts with the model unloaded, clearing Ollama's prompt cache,
    unless [eval] unload_model is off."""
    monkeypatch.setattr("web_goal_agent.eval.runner.Browser", lambda config: _Borrowed(browser))
    model = _UnloadRecorder([tool("finish", answer="Done"), verdict(True)])
    config = AgentConfig(eval=EvalConfig(sites_dir=PAGES_DIR, unload_model=unload))
    run_eval([task("one")], config, model, tmp_path, read_gpu=lambda: ())
    assert model.unloaded_after == ([0] if unload else [])
    assert len(model.requests) == 2


def test_eval_records_how_much_of_the_model_was_on_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser: Browser
) -> None:
    """R7.4: each task records the model's share of GPU memory, read after the task."""
    monkeypatch.setattr("web_goal_agent.eval.runner.Browser", lambda config: _Borrowed(browser))
    memory = ModelMemory(size_bytes=6_000, vram_bytes=5_000)
    model = FakeChatModel([tool("finish", answer="Done"), verdict(True)], memory=memory)
    config = AgentConfig(eval=EvalConfig(sites_dir=PAGES_DIR))
    result = run_eval([task("one")], config, model, tmp_path, read_gpu=lambda: ())
    assert result.results[0].model_memory == memory


class _Borrowed:
    """Context manager that hands out an existing browser without closing it."""

    def __init__(self, browser: Browser) -> None:
        self._browser = browser

    def __enter__(self) -> Browser:
        return self._browser

    def __exit__(self, *exc: object) -> None:
        pass

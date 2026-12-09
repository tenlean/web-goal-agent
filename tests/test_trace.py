"""The run trace, run.json (SPEC.md R6.1)."""

import json
from pathlib import Path

import pytest

from tests.fakes import FakeChatModel, tool, verdict
from web_goal_agent.actions.models import ActionError, FinishAction
from web_goal_agent.agent.loop import Agent
from web_goal_agent.agent.models import Outcome, Step
from web_goal_agent.agent.trace import (
    TRACE_FILE,
    TRACE_VERSION,
    EvalRecord,
    RunStatus,
    TraceError,
    add_eval_record,
    load_trace,
)
from web_goal_agent.browser import Browser
from web_goal_agent.config import AgentConfig, LoopConfig
from web_goal_agent.eval.checks import CheckResult
from web_goal_agent.providers.base import ProviderError

GOAL = "Click the count button once"
COUNT_BUTTON = 2


def run_agent(
    browser: Browser, pages_url: str, run_dir: Path, model: FakeChatModel, **loop_settings: int
) -> None:
    config = AgentConfig(agent=LoopConfig(**loop_settings))
    Agent(browser, model, config, run_dir=run_dir).run(GOAL, f"{pages_url}/actions.html")


def test_finished_run_is_recorded_in_run_json(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1: run.json holds the goal, config, model, outcome, totals and every step."""
    model = FakeChatModel(
        replies=[
            tool("click", element_id=COUNT_BUTTON),
            tool("finish", answer="Clicked once"),
            verdict(passed=True, reason="The count shows 1."),
        ],
        reasoning="The count button is [2].",
    )
    run_agent(browser, pages_url, tmp_path, model, max_steps=7)

    trace = load_trace(tmp_path)
    assert trace.trace_version == TRACE_VERSION
    assert trace.status is RunStatus.FINISHED
    assert (trace.goal, trace.outcome, trace.answer) == (GOAL, Outcome.SUCCESS, "Clicked once")
    assert (trace.provider, trace.model) == ("fake", "fake-model")
    assert trace.config.agent.max_steps == 7
    assert trace.finished_at is not None and trace.finished_at >= trace.started_at
    assert trace.duration_s > 0
    assert trace.totals.steps == 2
    assert trace.totals.model_calls == 3
    assert trace.totals.tokens.input_tokens == 300
    assert trace.totals.cost_usd == pytest.approx(0.003)
    assert trace.totals.served_models == ("fake-model",)


def test_each_step_record_has_what_the_model_saw_and_did(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1: per step: observation, reasoning, action, result, screenshot, tokens, timing."""
    model = FakeChatModel(
        replies=[
            tool("click", element_id=COUNT_BUTTON),
            tool("finish", answer="Clicked once"),
            verdict(passed=True, reason="The count shows 1."),
        ],
        reasoning="The count button is [2].",
    )
    run_agent(browser, pages_url, tmp_path, model)

    first, last = load_trace(tmp_path).steps
    assert first.url.endswith("/actions.html")
    assert first.snapshot is not None and '[2] button "Count"' in first.snapshot.text
    assert first.reasoning == "The count button is [2]."
    assert first.action is not None and first.action.describe() == "click(element_id=2)"
    assert first.result.ok
    assert first.model_call is not None and first.model_call.tokens.output_tokens == 10
    assert first.duration_ms > 0
    assert last.verification is not None
    assert last.verification.reason == "The count shows 1."


def test_screenshot_paths_are_relative_to_the_run_folder(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1: the run folder can be moved; screenshots are found relative to run.json."""
    run_dir = tmp_path / "run"
    run_agent(browser, pages_url, run_dir, FakeChatModel(replies=[tool("give_up", reason="x")]))
    moved = run_dir.rename(tmp_path / "moved")

    (step,) = load_trace(moved).steps
    assert step.screenshot_path == Path("step-001.png")
    assert (moved / step.screenshot_path).is_file()


def test_trace_is_saved_after_every_step(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R6.1: a run that is still going already has every finished step on disk."""
    seen: list[tuple[RunStatus, int]] = []

    def check_trace(_: Step) -> None:
        trace = load_trace(tmp_path)
        seen.append((trace.status, len(trace.steps)))

    model = FakeChatModel(replies=[tool("scroll", direction="down"), tool("give_up", reason="x")])
    agent = Agent(browser, model, AgentConfig(), run_dir=tmp_path, on_step=check_trace)
    agent.run(GOAL, f"{pages_url}/actions.html")

    assert seen == [(RunStatus.RUNNING, 1), (RunStatus.RUNNING, 2)]
    assert sorted(path.name for path in tmp_path.glob("*.json*")) == [TRACE_FILE]


def test_crashed_run_is_recorded_as_errored(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1: a run that crashes keeps the steps it took and says why it stopped."""
    model = FakeChatModel(
        replies=[tool("scroll", direction="down"), ProviderError("Ollama timed out")]
    )
    with pytest.raises(ProviderError):
        run_agent(browser, pages_url, tmp_path, model)

    trace = load_trace(tmp_path)
    assert trace.status is RunStatus.ERRORED
    assert trace.error == "ProviderError: Ollama timed out"
    assert trace.outcome is None
    assert len(trace.steps) == 2
    assert trace.finished_at is not None


def test_step_in_progress_at_a_crash_is_saved(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1: the step a run crashed in keeps the page the model was shown and its screenshot."""
    model = FakeChatModel(
        replies=[tool("scroll", direction="down"), ProviderError("Ollama timed out")]
    )
    with pytest.raises(ProviderError):
        run_agent(browser, pages_url, tmp_path, model)

    crashed = load_trace(tmp_path).steps[-1]
    assert crashed.number == 2
    assert crashed.action is None
    assert crashed.model_call is None
    assert crashed.result.error is ActionError.CRASHED
    assert crashed.result.message == (
        "The run crashed during this step: ProviderError: Ollama timed out"
    )
    assert crashed.snapshot is not None
    assert crashed.screenshot_path == Path("step-002.png")
    assert (tmp_path / "step-002.png").is_file()


def test_crash_after_the_model_chose_keeps_its_choice(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1: a crash in the answer check still records the answer and the reasoning."""
    model = FakeChatModel(
        replies=[tool("finish", answer="42"), ProviderError("Ollama timed out")],
        reasoning="The count is shown.",
    )
    with pytest.raises(ProviderError):
        run_agent(browser, pages_url, tmp_path, model)

    (crashed,) = load_trace(tmp_path).steps
    assert crashed.action == FinishAction(answer="42")
    assert crashed.reasoning == "The count is shown."
    assert crashed.model_call is not None
    assert crashed.result.error is ActionError.CRASHED


def test_run_with_no_steps_is_recorded(browser: Browser, tmp_path: Path) -> None:
    """R6.1: a start page that never loads still leaves a trace with the outcome."""
    config = AgentConfig(agent=LoopConfig(max_navigation_failures=1))
    Agent(browser, FakeChatModel(replies=[]), config, run_dir=tmp_path).run(
        GOAL, "http://127.0.0.1:1/"
    )
    trace = load_trace(tmp_path)
    assert trace.outcome is Outcome.NAVIGATION_ERROR
    assert trace.steps == ()
    assert trace.reason.startswith("Could not load the start page")


def test_eval_record_is_added_to_the_trace(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1/R7.4: the eval's checks and final outcome are kept with the run."""
    model = FakeChatModel(replies=[tool("finish", answer="42"), verdict(passed=True)])
    run_agent(browser, pages_url, tmp_path, model)
    record = EvalRecord(
        task="count-task",
        outcome=Outcome.FALSE_SUCCESS,
        reason="Success check failed",
        checks=(CheckResult(check='answer contains "7"', passed=False, detail="Answer: 42"),),
    )
    add_eval_record(tmp_path, record)

    trace = load_trace(tmp_path)
    assert trace.outcome is Outcome.SUCCESS
    assert trace.eval == record
    assert trace.final_outcome is Outcome.FALSE_SUCCESS


def test_missing_trace_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match=r"No run\.json in"):
        load_trace(tmp_path)


def test_trace_from_another_format_version_is_refused(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    run_agent(browser, pages_url, tmp_path, FakeChatModel(replies=[tool("give_up", reason="x")]))
    path = tmp_path / TRACE_FILE
    data = json.loads(path.read_text())
    data["trace_version"] = TRACE_VERSION + 1
    path.write_text(json.dumps(data))
    with pytest.raises(TraceError, match=f"has trace format {TRACE_VERSION + 1}"):
        load_trace(tmp_path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "is not valid JSON"),
        (json.dumps({"trace_version": TRACE_VERSION, "goal": 3}), "is not a valid trace"),
    ],
)
def test_broken_trace_is_a_clear_error(tmp_path: Path, content: str, message: str) -> None:
    (tmp_path / TRACE_FILE).write_text(content)
    with pytest.raises(TraceError, match=message):
        load_trace(tmp_path)

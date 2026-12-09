"""Tests for the eval report and results.json (R7.4, R9.4)."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from web_goal_agent.agent.models import Outcome
from web_goal_agent.eval.checks import CheckResult
from web_goal_agent.eval.gpu import parse_line
from web_goal_agent.eval.report import format_report, summarise, write_results
from web_goal_agent.eval.runner import EvalResult, TaskResult
from web_goal_agent.providers.base import ModelMemory, TokenUsage

PASS = CheckResult(check='answer contains "x"', passed=True)
FAIL = CheckResult(check='answer contains "y"', passed=False, detail="Answer: z")


def task_result(name: str, tmp_path: Path, outcome: Outcome | None, **fields: object) -> TaskResult:
    defaults: dict[str, object] = {
        "task": name,
        "site": "shop",
        "goal": "g",
        "outcome": outcome,
        "steps": 3,
        "duration_s": 20.0,
        "tokens": TokenUsage(input_tokens=3_000, output_tokens=400),
        "cost_usd": 0.01,
        "model_calls": 4,
        "served_models": ("claude-opus-5-5",),
        "run_dir": tmp_path / name,
    }
    return TaskResult.model_validate({**defaults, **fields})


@pytest.fixture
def result(tmp_path: Path) -> EvalResult:
    return EvalResult(
        started_at=datetime(2026, 12, 8, 10, 0),
        provider="anthropic",
        model="claude-opus-5-5",
        eval_dir=tmp_path,
        results=(
            task_result("price", tmp_path, Outcome.SUCCESS, checks=(PASS,)),
            task_result(
                "cart",
                tmp_path,
                Outcome.FALSE_SUCCESS,
                agent_outcome=Outcome.SUCCESS,
                reason='Success check failed: answer contains "y" (Answer: z)',
                checks=(PASS, FAIL),
                fallback_calls=2,
                served_models=("claude-opus-5-5", "claude-opus-4-8"),
            ),
            task_result("docs", tmp_path, Outcome.GAVE_UP, reason="Not documented", cost_usd=0.02),
            task_result(
                "broken",
                tmp_path,
                None,
                error="server overloaded",
                steps=0,
                tokens=TokenUsage(),
                cost_usd=0.0,
                model_calls=0,
                served_models=(),
            ),
        ),
    )


def test_summary_counts_successes_and_outcomes(result: EvalResult) -> None:
    """R7.4: success rate over completed runs and how often each outcome occurred; errored
    runs are counted separately, not as agent failures."""
    summary = summarise(result)
    assert summary.tasks == 4
    assert summary.completed == 3
    assert summary.errored == 1
    assert summary.successes == 1
    assert summary.success_rate == pytest.approx(1 / 3)
    assert summary.outcome_counts == {"success": 1, "gave_up": 1, "false_success": 1}
    assert summary.steps == 9
    assert summary.cost_usd == pytest.approx(0.04)


def test_summary_attributes_fallback_work(result: EvalResult) -> None:
    """R9.4/R7.4: the summary says which models answered and where a fallback was used."""
    summary = summarise(result)
    assert summary.served_models == ("claude-opus-5-5", "claude-opus-4-8")
    assert summary.fallback_calls == 2
    assert summary.model_calls == 12
    assert summary.tasks_with_fallback == ("cart",)


def test_unknown_cost_anywhere_makes_total_unknown(result: EvalResult, tmp_path: Path) -> None:
    """R9.4: one unpriced task makes the total cost unknown, not too low."""
    unpriced = result.model_copy(
        update={
            "results": (*result.results, task_result("x", tmp_path, Outcome.SUCCESS, cost_usd=None))
        }
    )
    assert summarise(unpriced).cost_usd is None


def test_report_table_and_summary(result: EvalResult) -> None:
    """R7.4: per-task steps, time, tokens and cost, then totals and the reasons for failures."""
    lines = format_report(result).splitlines()
    assert lines[0].split() == [
        "Task",
        "Outcome",
        "Expected",
        "Checks",
        "Steps",
        "Time",
        "Tokens",
        "in/out",
        "Cost",
        "Answered",
        "by",
    ]
    assert lines[2].split() == [
        "price",
        "success",
        "-",
        "1/1",
        "3",
        "20s",
        "3,000/400",
        "$0.0100",
        "claude-opus-5-5",
    ]
    assert "(fallback x2)" in lines[3]
    assert lines[5].split()[:4] == ["broken", "error", "-", "-"]
    text = "\n".join(lines)
    assert "Success rate: 1/3 completed (33.3%) | Errored: 1 of 4 (not counted in the rate)" in text
    assert "Outcomes: success 1, gave_up 1, false_success 1" in text
    assert "Totals: 9 steps, 1m 20s, 9,000 in / 1,200 out tokens, cost $0.0400" in text
    assert (
        "Configured model: anthropic / claude-opus-5-5; "
        "models that answered: claude-opus-5-5, claude-opus-4-8" in text
    )
    assert "Fallback model answered 2 of 12 calls, in tasks: cart" in text
    assert "Sampling for local models: default temperature, no fixed seed" in text
    assert '- cart: false_success: Success check failed: answer contains "y" (Answer: z)' in text
    assert "- docs: gave_up: Not documented" in text
    assert (
        "Errored (not agent failures; rerun these with --task):\n- broken: server overloaded"
        in text
    )


def test_designed_to_fail_tasks_are_reported_apart(result: EvalResult, tmp_path: Path) -> None:
    """R7.4: tasks designed to fail don't count against the success rate; the report says
    whether each one failed the way it was supposed to."""
    designed = (
        task_result("fail-captcha", tmp_path, Outcome.BLOCKED, expected=Outcome.BLOCKED),
        task_result(
            "fail-circle",
            tmp_path,
            Outcome.GAVE_UP,
            expected=Outcome.STUCK_LOOP,
            reason="The button goes nowhere",
        ),
        task_result("fail-login", tmp_path, None, expected=Outcome.BLOCKED, error="timed out"),
    )
    mixed = result.model_copy(update={"results": (*result.results, *designed)})
    summary = summarise(mixed)
    assert (summary.successes, summary.regular.completed) == (1, 3)
    assert summary.designed_to_fail.model_dump() == {
        "tasks": 3,
        "completed": 2,
        "errored": 1,
        "as_planned": 1,
        "rate": 0.5,
    }
    assert summary.outcome_counts["blocked"] == 1

    text = format_report(mixed)
    lines = text.splitlines()
    assert lines[6].split()[:3] == ["fail-captcha", "blocked", "blocked"]
    assert lines[6].split()[3] == "✓"
    assert lines[7].split()[:4] == ["fail-circle", "gave_up", "stuck_loop", "✗"]
    assert lines[8].split()[:3] == ["fail-login", "error", "blocked"]
    assert "Success rate: 1/3 completed (33.3%) | Errored: 1 of 4 (not counted in the rate)" in text
    assert (
        "Designed to fail, failed as designed: 1/2 completed (50.0%) | "
        "Errored: 1 of 3 (not counted in the rate)" in text
    )
    assert (
        "Designed to fail, but not the way they were meant to:\n"
        "- fail-circle: expected stuck_loop, got gave_up: The button goes nowhere" in text
    )
    assert "- fail-captcha" not in text


def test_averages_and_model_speed(result: EvalResult) -> None:
    """R7.4: mean steps and time per completed task, and how fast the model wrote."""
    timed = result.model_copy(
        update={
            "results": tuple(
                task.model_copy(update={"model_seconds": 10.0}) for task in result.results
            )
        }
    )
    summary = summarise(timed)
    assert summary.mean_steps == 3
    assert summary.mean_duration_s == 20
    assert summary.output_tokens_per_s == pytest.approx(1_200 / 40)
    assert "Per completed task: 3.0 steps, 20s | Model output: 30.0 tokens/s" in format_report(
        timed
    )


def test_gpu_state_is_reported_when_it_was_read(result: EvalResult) -> None:
    """R7.4: the GPU's state at the start and end of the run, to explain a slow run."""
    assert "GPU (" not in format_report(result)
    start = parse_line("RTX, 61, 1905, 2115, 150.2, 97, 0x0")
    end = parse_line("RTX, 87, 1410, 2115, 128.4, 98, 0x40")
    text = format_report(result.model_copy(update={"gpu_start": (start,), "gpu_end": (end,)}))
    assert (
        "GPU (RTX): at start 61°C, 1905/2115 MHz, 150 W, 97% busy | "
        "at end 87°C, 1410/2115 MHz, 128 W, 98% busy, slowing down: thermal (hardware)" in text
    )


FULL = ModelMemory(size_bytes=6_200_000_000, vram_bytes=6_200_000_000)
PARTLY = ModelMemory(size_bytes=6_200_000_000, vram_bytes=5_300_000_000)


def test_model_memory_is_reported_when_it_was_read(result: EvalResult) -> None:
    """R7.4: how much of a local model was on the GPU; a hosted model has no line."""
    assert "Model memory" not in format_report(result)
    on_gpu = [task.model_copy(update={"model_memory": FULL}) for task in result.results[:3]]
    text = format_report(result.model_copy(update={"results": (*on_gpu, result.results[3])}))
    assert "Model memory: 100% on the GPU (6.2 GB), read after 3 of 4 tasks" in text


def test_model_partly_on_the_cpu_is_flagged(result: EvalResult) -> None:
    """R7.4: a model that didn't fit on the GPU is called out, since it can change results."""
    memories = (FULL, PARTLY, PARTLY, None)
    tasks = tuple(
        task.model_copy(update={"model_memory": memory})
        for task, memory in zip(result.results, memories, strict=True)
    )
    partly = result.model_copy(update={"results": tasks})
    summary = summarise(partly)
    assert summary.least_on_gpu == PARTLY
    assert summary.tasks_partly_on_cpu == ("cart", "docs")
    assert (
        "Model memory: as little as 85% on the GPU (5.3 of 6.2 GB), read after 3 of 4 tasks. "
        "Partly on the CPU after 2 of them: slower, and results may differ from a run fully "
        "on the GPU" in format_report(partly)
    )


def test_results_json_has_summary_and_every_task(result: EvalResult) -> None:
    """R7.4: results.json keeps the summary and full per-task results for later comparison."""
    path = write_results(result)
    data = json.loads(path.read_text())
    assert path.name == "results.json"
    assert data["summary"]["success_rate"] == pytest.approx(1 / 3)
    assert data["summary"]["errored"] == 1
    assert data["model"] == "claude-opus-5-5"
    assert [task["task"] for task in data["results"]] == ["price", "cart", "docs", "broken"]
    assert data["results"][1]["fallback_calls"] == 2
    assert data["results"][1]["checks"][1] == {
        "check": 'answer contains "y"',
        "passed": False,
        "detail": "Answer: z",
    }


def test_all_errored_run_has_no_success_rate(result: EvalResult) -> None:
    """R7.4: if nothing completed, the rate is n/a rather than a misleading 0%."""
    only_errors = result.model_copy(update={"results": (result.results[3],)})
    summary = summarise(only_errors)
    assert summary.success_rate is None
    assert "Success rate: 0/0 completed (n/a) | Errored: 1 of 1" in format_report(only_errors)

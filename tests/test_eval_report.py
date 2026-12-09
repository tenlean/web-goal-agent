"""Tests for the eval report and results.json (R7.4, R9.4)."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from web_goal_agent.agent.models import Outcome
from web_goal_agent.eval.checks import CheckResult
from web_goal_agent.eval.report import format_report, summarise, write_results
from web_goal_agent.eval.runner import EvalResult, TaskResult
from web_goal_agent.providers.base import TokenUsage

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
        "1/1",
        "3",
        "20s",
        "3,000/400",
        "$0.0100",
        "claude-opus-5-5",
    ]
    assert "(fallback x2)" in lines[3]
    assert lines[5].split()[:3] == ["broken", "error", "-"]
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

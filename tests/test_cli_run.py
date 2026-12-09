"""Tests for `agent run`: provider errors and output formatting (R8, R9.2, R9.4, R9.5).

These run in-process without a browser: the provider check happens before
the browser starts, and formatting is tested on hand-built steps. The full
loop is covered with a fake model in test_loop.py.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from web_goal_agent.actions.models import ActionError, ActionResult, ClickAction, FinishAction
from web_goal_agent.agent.models import Outcome, RunResult, Step, Verification
from web_goal_agent.cli import EXIT_ERROR, app, format_step, format_summary
from web_goal_agent.providers.base import ModelCall, TokenUsage

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parent.parent


def call(served: str = "qwen3:8b", cost: float | None = 0.0) -> ModelCall:
    return ModelCall(
        provider="ollama",
        requested_model="qwen3:8b",
        served_model=served,
        fallback_used=served != "qwen3:8b",
        tokens=TokenUsage(input_tokens=1_500, output_tokens=40),
        cost_usd=cost,
        latency_ms=2_300,
    )


def test_run_without_claude_credentials_explains_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    """R9.5: choosing Claude with no key fails before the browser starts, saying what to do."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(
        app, ["run", "goal", "--start", "http://x.test", "--provider", "anthropic"]
    )
    assert result.exit_code == EXIT_ERROR
    assert "Set ANTHROPIC_API_KEY" in result.output


def test_run_with_ollama_down_explains_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    """R9.5: if Ollama isn't reachable, the error says to start it."""
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(app, ["run", "goal", "--start", "http://x.test", "--provider", "ollama"])
    assert result.exit_code == EXIT_ERROR
    assert "Ollama isn't running at http://127.0.0.1:1" in result.output


def test_run_with_unknown_provider_lists_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    """R9.2: --provider must be one of the configured providers."""
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(app, ["run", "goal", "--start", "http://x.test", "--provider", "gpt"])
    assert result.exit_code == EXIT_ERROR
    assert "anthropic, ollama" in result.output


def test_step_line_shows_action_result_and_cost() -> None:
    """R9.4: each step prints its action, result, tokens and latency."""
    step = Step(
        number=1,
        url="u",
        title="t",
        action=ClickAction(element_id=5),
        result=ActionResult.success("Clicked [5]"),
        model_call=call(),
    )
    assert format_step(step) == (
        "[1] click(element_id=5) -> ok: Clicked [5]  (1,500 in / 40 out, 2.3s)"
    )


def test_step_line_flags_fallback_and_verification() -> None:
    """R9.4: a step answered by a fallback model says which model actually answered."""
    step = Step(
        number=3,
        url="u",
        title="t",
        action=FinishAction(answer="$12.50"),
        result=ActionResult.success("Answer verified."),
        model_call=call(served="claude-opus-4-8"),
        verification=Verification(passed=True, reason="Price shown.", model_call=call()),
    )
    assert format_step(step).splitlines() == [
        '[3] finish(answer="$12.50") -> ok: Answer verified.  '
        "(1,500 in / 40 out, 2.3s, answered by fallback claude-opus-4-8)",
        "    verification passed: Price shown.",
    ]


def test_summary_reports_outcome_totals_and_models(tmp_path: Path) -> None:
    """R9.4: the summary shows the outcome, totals, models that answered and fallback use."""
    steps = (
        Step(
            number=1,
            url="u",
            title="t",
            action=FinishAction(answer="$12.50"),
            result=ActionResult.success("Answer verified."),
            model_call=call(served="claude-opus-4-8", cost=0.01),
            verification=Verification(passed=True, reason="ok", model_call=call(cost=0.002)),
        ),
    )
    result = RunResult(
        goal="g",
        start_url="s",
        outcome=Outcome.SUCCESS,
        answer="$12.50",
        steps=steps,
        run_dir=tmp_path,
    )
    lines = format_summary(result, elapsed_s=12.34).splitlines()
    assert lines[0] == "Outcome: success"
    assert lines[1] == "Answer: $12.50"
    assert lines[2] == "Steps: 1 | Tokens: 3,000 in, 80 out | Cost: $0.0120 | Time: 12.3s"
    assert lines[3] == "Models that answered: claude-opus-4-8, qwen3:8b"
    assert lines[4] == "Fallback model answered 1 of 2 calls"
    assert lines[5] == f"Trace and screenshots: {tmp_path}"
    assert lines[6] == f"Replay it: uv run agent replay {tmp_path}"


def test_summary_says_when_cost_is_unknown(tmp_path: Path) -> None:
    """R9.4: an unpriced model shows an unknown cost instead of $0."""
    step = Step(
        number=1,
        url="u",
        title="t",
        action=None,
        result=ActionResult.success(),
        model_call=call(cost=None),
    )
    result = RunResult(
        goal="g",
        start_url="s",
        outcome=Outcome.STEP_BUDGET,
        reason="Reached the limit of 1 steps.",
        steps=(step,),
        run_dir=tmp_path,
    )
    assert "Cost: unknown (model not in [pricing])" in format_summary(result, elapsed_s=1)


def test_step_line_for_a_blocked_page() -> None:
    """R4 blocked: a step where the model wasn't asked says so instead of showing tokens."""
    step = Step(
        number=1,
        url="u",
        title="t",
        action=None,
        result=ActionResult.failure(
            ActionError.BLOCKED, "Paywall detected: the page shows a paywall"
        ),
    )
    assert format_step(step) == (
        "[1] (no action) -> blocked: Paywall detected: the page shows a paywall  (model not asked)"
    )

"""Summarise an eval run for people (a table) and for tools (results.json) (SPEC.md R7.4).

The report answers: how many tasks succeeded, how each run ended, what it
cost in steps, time, tokens and dollars, and which models actually did the
work. That last part matters when Claude's refusal fallback answers some
calls with a different model: a comparison must not credit the configured
model with another model's work.
"""

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from web_goal_agent.agent.models import Outcome
from web_goal_agent.eval.runner import EvalResult, TaskResult
from web_goal_agent.providers.base import TokenUsage

ERROR_LABEL = "error"
RESULTS_FILE = "results.json"


class EvalSummary(BaseModel):
    """Totals across every task in an eval run."""

    model_config = ConfigDict(frozen=True)

    tasks: int
    successes: int
    success_rate: float
    outcome_counts: dict[str, int]
    steps: int
    duration_s: float
    tokens: TokenUsage
    cost_usd: float | None
    model_calls: int
    fallback_calls: int
    served_models: tuple[str, ...]
    tasks_with_fallback: tuple[str, ...]


def summarise(result: EvalResult) -> EvalSummary:
    """Add up the per-task results."""
    tasks = result.results
    successes = sum(task.succeeded for task in tasks)
    counts = Counter(_outcome_label(task) for task in tasks)
    order = [str(outcome) for outcome in Outcome] + [ERROR_LABEL]
    costs = [task.cost_usd for task in tasks]
    return EvalSummary(
        tasks=len(tasks),
        successes=successes,
        success_rate=successes / len(tasks) if tasks else 0.0,
        outcome_counts={label: counts[label] for label in order if counts[label]},
        steps=sum(task.steps for task in tasks),
        duration_s=sum(task.duration_s for task in tasks),
        tokens=sum((task.tokens for task in tasks), TokenUsage()),
        cost_usd=None if any(c is None for c in costs) else sum(c for c in costs if c),
        model_calls=sum(task.model_calls for task in tasks),
        fallback_calls=sum(task.fallback_calls for task in tasks),
        served_models=tuple(dict.fromkeys(m for task in tasks for m in task.served_models)),
        tasks_with_fallback=tuple(task.task for task in tasks if task.fallback_calls),
    )


def format_report(result: EvalResult) -> str:
    """A per-task table followed by the summary."""
    summary = summarise(result)
    header = ("Task", "Outcome", "Checks", "Steps", "Time", "Tokens in/out", "Cost", "Answered by")
    rows = [header, *(_row(task) for task in result.results)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]
    lines.insert(1, "  ".join("-" * width for width in widths))

    lines.append("")
    lines.append(f"Success rate: {summary.successes}/{summary.tasks} ({summary.success_rate:.1%})")
    lines.append(
        "Outcomes: "
        + ", ".join(f"{label} {count}" for label, count in summary.outcome_counts.items())
    )
    lines.append(
        f"Totals: {summary.steps} steps, {_duration(summary.duration_s)}, "
        f"{summary.tokens.input_tokens:,} in / {summary.tokens.output_tokens:,} out tokens, "
        f"cost {_cost(summary.cost_usd)}"
    )
    lines.append(
        f"Configured model: {result.provider} / {result.model}; models that answered: "
        f"{', '.join(summary.served_models) or 'none'}"
    )
    if summary.fallback_calls:
        lines.append(
            f"Fallback model answered {summary.fallback_calls} of {summary.model_calls} calls, "
            f"in tasks: {', '.join(summary.tasks_with_fallback)}"
        )
    else:
        lines.append("Fallback model answered no calls.")
    failures = [task for task in result.results if not task.succeeded]
    if failures:
        lines.append("")
        lines.append("Not successful:")
        lines.extend(f"- {task.task}: {_why(task)}" for task in failures)
    return "\n".join(lines)


def write_results(result: EvalResult) -> Path:
    """Save the full results and summary as JSON in the eval folder."""
    path = result.eval_dir / RESULTS_FILE
    payload = {
        "summary": summarise(result).model_dump(mode="json"),
        **result.model_dump(mode="json"),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _row(task: TaskResult) -> tuple[str, ...]:
    passed = sum(check.passed for check in task.checks)
    answered_by = ", ".join(task.served_models) or "-"
    if task.fallback_calls:
        answered_by += f" (fallback x{task.fallback_calls})"
    return (
        task.task,
        _outcome_label(task),
        f"{passed}/{len(task.checks)}" if task.checks else "-",
        str(task.steps),
        f"{task.duration_s:.0f}s",
        f"{task.tokens.input_tokens:,}/{task.tokens.output_tokens:,}",
        _cost(task.cost_usd),
        answered_by,
    )


def _outcome_label(task: TaskResult) -> str:
    return ERROR_LABEL if task.outcome is None else str(task.outcome)


def _why(task: TaskResult) -> str:
    if task.error is not None:
        return f"error: {task.error}"
    return f"{task.outcome}: {task.reason}" if task.reason else str(task.outcome)


def _cost(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.4f}"


def _duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"

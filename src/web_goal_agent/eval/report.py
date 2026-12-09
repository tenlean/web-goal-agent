"""Summarise an eval run for people (a table) and for tools (results.json) (SPEC.md R7.4).

The report answers: how many tasks succeeded, how each run ended, what it
cost in steps, time, tokens and dollars, and which models actually did the
work. That last part matters when Claude's refusal fallback answers some
calls with a different model: a comparison must not credit the configured
model with another model's work.

Tasks designed to fail (R7.3) can't succeed, so they are kept out of the
success rate. They get their own line instead: how many failed the way
they were designed to, and which didn't.

A local model's share of GPU memory is recorded after each task. A model
that didn't fit ran partly on the CPU, which can change its results, so a
comparison should check both sides were fully on the GPU.

Errored runs (a provider outage, a harness bug) say nothing about the
agent, so they are kept out of the rates and the outcome counts, and
shown as their own count right next to each rate. They are never
dropped silently, and never counted as agent failures.
"""

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from web_goal_agent.agent.models import Outcome
from web_goal_agent.eval.runner import EvalResult, TaskResult
from web_goal_agent.providers.base import ModelMemory, TokenUsage

ERROR_LABEL = "error"
RESULTS_FILE = "results.json"


class RateSummary(BaseModel):
    """How a group of tasks went: how many completed, errored, and went as planned."""

    model_config = ConfigDict(frozen=True)

    tasks: int
    completed: int
    errored: int
    # Successes, or for tasks designed to fail, failures of the expected kind.
    as_planned: int
    # as_planned out of completed; None if none completed.
    rate: float | None


class EvalSummary(BaseModel):
    """Totals across every task in an eval run."""

    model_config = ConfigDict(frozen=True)

    tasks: int
    completed: int
    errored: int
    # Regular tasks: how many succeeded (R7.4).
    successes: int
    success_rate: float | None
    regular: RateSummary
    # Tasks designed to fail: how many failed the way they were meant to (R7.4).
    designed_to_fail: RateSummary
    # How each completed run ended; errored runs have no outcome.
    outcome_counts: dict[str, int]
    steps: int
    duration_s: float
    # Per completed task, so runs of different sizes compare; None if none completed.
    mean_steps: float | None
    mean_duration_s: float | None
    tokens: TokenUsage
    # Output tokens per second of waiting for the model: how fast it generated.
    output_tokens_per_s: float | None
    cost_usd: float | None
    model_calls: int
    fallback_calls: int
    served_models: tuple[str, ...]
    tasks_with_fallback: tuple[str, ...]
    # A local model's memory after each task: the reading with the least on the GPU,
    # how many tasks were read, and the tasks where part of the model was on the CPU.
    least_on_gpu: ModelMemory | None = None
    memory_readings: int = 0
    tasks_partly_on_cpu: tuple[str, ...] = ()


def summarise(result: EvalResult) -> EvalSummary:
    """Add up the per-task results."""
    tasks = result.results
    completed = [task for task in tasks if task.outcome is not None]
    regular = _rate([task for task in tasks if not task.designed_to_fail])
    counts = Counter(str(task.outcome) for task in completed)
    costs = [task.cost_usd for task in tasks]
    tokens = sum((task.tokens for task in tasks), TokenUsage())
    model_seconds = sum(task.model_seconds for task in tasks)
    memory = [(task.task, task.model_memory) for task in tasks if task.model_memory is not None]
    return EvalSummary(
        tasks=len(tasks),
        completed=len(completed),
        errored=len(tasks) - len(completed),
        successes=regular.as_planned,
        success_rate=regular.rate,
        regular=regular,
        designed_to_fail=_rate([task for task in tasks if task.designed_to_fail]),
        outcome_counts={str(o): counts[str(o)] for o in Outcome if counts[str(o)]},
        steps=sum(task.steps for task in tasks),
        duration_s=sum(task.duration_s for task in tasks),
        mean_steps=_mean([task.steps for task in completed]),
        mean_duration_s=_mean([task.duration_s for task in completed]),
        tokens=tokens,
        output_tokens_per_s=tokens.output_tokens / model_seconds if model_seconds else None,
        cost_usd=None if any(c is None for c in costs) else sum(c for c in costs if c),
        model_calls=sum(task.model_calls for task in tasks),
        fallback_calls=sum(task.fallback_calls for task in tasks),
        served_models=tuple(dict.fromkeys(m for task in tasks for m in task.served_models)),
        tasks_with_fallback=tuple(task.task for task in tasks if task.fallback_calls),
        least_on_gpu=min((m for _, m in memory), key=lambda m: m.gpu_share, default=None),
        memory_readings=len(memory),
        tasks_partly_on_cpu=tuple(name for name, m in memory if not m.fully_on_gpu),
    )


def _rate(tasks: list[TaskResult]) -> RateSummary:
    completed = [task for task in tasks if task.outcome is not None]
    as_planned = sum(task.went_as_expected for task in completed)
    return RateSummary(
        tasks=len(tasks),
        completed=len(completed),
        errored=len(tasks) - len(completed),
        as_planned=as_planned,
        rate=as_planned / len(completed) if completed else None,
    )


def _mean(values: list[float] | list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def format_report(result: EvalResult) -> str:
    """A per-task table followed by the summary."""
    summary = summarise(result)
    header = (
        "Task",
        "Outcome",
        "Expected",
        "Checks",
        "Steps",
        "Time",
        "Tokens in/out",
        "Cost",
        "Answered by",
    )
    rows = [header, *(_row(task) for task in result.results)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]
    lines.insert(1, "  ".join("-" * width for width in widths))

    lines.append("")
    lines.append(_success_line(summary))
    if summary.designed_to_fail.tasks:
        lines.append(_designed_line(summary.designed_to_fail))
    lines.append(
        "Outcomes: "
        + (
            ", ".join(f"{label} {count}" for label, count in summary.outcome_counts.items())
            or "none"
        )
    )
    lines.append(
        f"Totals: {summary.steps} steps, {format_duration(summary.duration_s)}, "
        f"{summary.tokens.input_tokens:,} in / {summary.tokens.output_tokens:,} out tokens, "
        f"cost {_cost(summary.cost_usd)}"
    )
    lines.append(_averages_line(summary))
    lines.append(
        f"Configured model: {result.provider} / {result.model}; models that answered: "
        f"{', '.join(summary.served_models) or 'none'}"
    )
    lines.append(_sampling_line(result))
    if result.gpu_start or result.gpu_end:
        lines.append(gpu_line(result))
    memory = memory_line(summary)
    if memory is not None:
        lines.append(memory)
    if summary.fallback_calls:
        lines.append(
            f"Fallback model answered {summary.fallback_calls} of {summary.model_calls} calls, "
            f"in tasks: {', '.join(summary.tasks_with_fallback)}"
        )
    else:
        lines.append("Fallback model answered no calls.")
    failures = [t for t in result.results if t.outcome is not None and not t.designed_to_fail]
    failures = [t for t in failures if not t.succeeded]
    if failures:
        lines.append("")
        lines.append("Not successful:")
        lines.extend(
            f"- {task.task}: {task.outcome}" + (f": {task.reason}" if task.reason else "")
            for task in failures
        )
    off_plan = [
        t for t in result.results if t.designed_to_fail and t.outcome and not t.went_as_expected
    ]
    if off_plan:
        lines.append("")
        lines.append("Designed to fail, but not the way they were meant to:")
        lines.extend(
            f"- {task.task}: expected {task.expected}, got {task.outcome}"
            + (f": {task.reason}" if task.reason else "")
            for task in off_plan
        )
    errored = [task for task in result.results if task.outcome is None]
    if errored:
        lines.append("")
        lines.append("Errored (not agent failures; rerun these with --task):")
        lines.extend(f"- {task.task}: {task.error}" for task in errored)
    return "\n".join(lines)


def _success_line(summary: EvalSummary) -> str:
    return "Success rate: " + _rate_text(summary.regular)


def _designed_line(designed: RateSummary) -> str:
    return "Designed to fail, failed as designed: " + _rate_text(designed)


def _rate_text(group: RateSummary) -> str:
    rate = "n/a" if group.rate is None else f"{group.rate:.1%}"
    text = f"{group.as_planned}/{group.completed} completed ({rate})"
    if group.errored:
        return text + f" | Errored: {group.errored} of {group.tasks} (not counted in the rate)"
    return text + " | Errored: 0"


def _averages_line(summary: EvalSummary) -> str:
    if summary.mean_steps is None or summary.mean_duration_s is None:
        return "Per completed task: n/a"
    speed = "n/a" if summary.output_tokens_per_s is None else f"{summary.output_tokens_per_s:.1f}"
    return (
        f"Per completed task: {summary.mean_steps:.1f} steps, "
        f"{format_duration(summary.mean_duration_s)} | Model output: {speed} tokens/s"
    )


def _sampling_line(result: EvalResult) -> str:
    temperature = (
        "default temperature"
        if result.temperature is None
        else f"temperature {result.temperature:g}"
    )
    seed = "no fixed seed" if result.seed is None else f"seed {result.seed}"
    return f"Sampling for local models: {temperature}, {seed}"


def gpu_line(result: EvalResult) -> str:
    """The GPU's state at the start and end of the run, e.g. to spot heat throttling."""
    start = "; ".join(gpu.describe() for gpu in result.gpu_start) or "not read"
    end = "; ".join(gpu.describe() for gpu in result.gpu_end) or "not read"
    names = ", ".join(dict.fromkeys(gpu.name for gpu in (*result.gpu_start, *result.gpu_end)))
    return f"GPU ({names}): at start {start} | at end {end}"


def memory_line(summary: EvalSummary) -> str | None:
    """How much of the local model was on the GPU, flagging tasks where some was on the CPU;
    None if it wasn't read (a hosted model, say)."""
    memory = summary.least_on_gpu
    if memory is None:
        return None
    read = f"read after {summary.memory_readings} of {summary.tasks} tasks"
    if not summary.tasks_partly_on_cpu:
        return f"Model memory: {memory.describe()}, {read}"
    return (
        f"Model memory: as little as {memory.describe()}, {read}. Partly on the CPU after "
        f"{len(summary.tasks_partly_on_cpu)} of them: slower, and results may differ from "
        "a run fully on the GPU"
    )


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
        _expected_label(task),
        f"{passed}/{len(task.checks)}" if task.checks else "-",
        str(task.steps),
        f"{task.duration_s:.0f}s",
        f"{task.tokens.input_tokens:,}/{task.tokens.output_tokens:,}",
        _cost(task.cost_usd),
        answered_by,
    )


def _outcome_label(task: TaskResult) -> str:
    return ERROR_LABEL if task.outcome is None else str(task.outcome)


def _expected_label(task: TaskResult) -> str:
    """For a task designed to fail: its expected outcome, ticked if it ended that way."""
    if task.expected is None:
        return "-"
    if task.outcome is None:
        return str(task.expected)
    return f"{task.expected} {'✓' if task.went_as_expected else '✗'}"


def _cost(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.4f}"


def format_duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"

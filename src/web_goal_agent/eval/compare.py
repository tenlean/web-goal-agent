"""Compare eval runs of the same tasks under different configurations (SPEC.md R7.5).

``eval --compare A B`` runs the suite once per configuration, then this
module lines the results up side by side: the success rate, how many
tasks designed to fail failed as designed, the outcome breakdown, cost
in steps, time and model speed, how much of each model was on the GPU,
and each task's outcome under each configuration, with the tasks where
they differ marked.
"""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from web_goal_agent.agent.models import Outcome
from web_goal_agent.eval.report import (
    ERROR_LABEL,
    EvalSummary,
    RateSummary,
    format_duration,
    summarise,
)
from web_goal_agent.eval.runner import EvalResult, TaskResult

COMPARISON_FILE = "comparison.json"
DIFFERS_MARK = "*"


class ComparedConfig(BaseModel):
    """One side of a comparison: the config file it came from and its eval results."""

    model_config = ConfigDict(frozen=True)

    label: str
    config_file: Path
    result: EvalResult


def format_comparison(sides: Sequence[ComparedConfig]) -> str:
    """The comparison as three tables: summary, outcomes, and every task."""
    summaries = [summarise(side.result) for side in sides]
    labels = [side.label for side in sides]
    sections = [
        _table(["", *labels], _summary_rows(sides, summaries)),
        _table(["Outcome", *labels], _outcome_rows(sides)),
        _table(["Task", *labels, ""], _task_rows(sides)),
        f"{DIFFERS_MARK} the configurations ended this task differently. "
        "✓/✗ a task designed to fail did / didn't fail as designed.",
    ]
    return "\n\n".join(sections)


def write_comparison(folder: Path, sides: Sequence[ComparedConfig]) -> Path:
    """Save the comparison as JSON: each configuration's summary and every task's outcomes."""
    payload = {
        "configs": [
            {
                "label": side.label,
                "config_file": str(side.config_file),
                "provider": side.result.provider,
                "model": side.result.model,
                "results_folder": str(side.result.eval_dir),
                "summary": summarise(side.result).model_dump(mode="json"),
            }
            for side in sides
        ],
        "tasks": [
            {
                "task": name,
                "expected": _expected(sides, name),
                "outcomes": {side.label: _outcome_label(_result_for(side, name)) for side in sides},
            }
            for name in _task_names(sides)
        ],
    }
    path = folder / COMPARISON_FILE
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _summary_rows(sides: Sequence[ComparedConfig], summaries: list[EvalSummary]) -> list[list[str]]:
    rows = [
        ["Model", *(f"{s.result.provider} / {s.result.model}" for s in sides)],
        ["Success rate", *(_rate_cell(summary.regular) for summary in summaries)],
    ]
    if any(summary.designed_to_fail.tasks for summary in summaries):
        rows.append(
            ["Failed as designed", *(_rate_cell(summary.designed_to_fail) for summary in summaries)]
        )
    rows += [
        ["Errored", *(f"{summary.errored} of {summary.tasks}" for summary in summaries)],
        ["Steps per task", *(_number(summary.mean_steps, "{:.1f}") for summary in summaries)],
        ["Time per task", *(_seconds(summary.mean_duration_s) for summary in summaries)],
        [
            "Model output",
            *(_number(summary.output_tokens_per_s, "{:.1f} tokens/s") for summary in summaries),
        ],
        ["Total time", *(format_duration(summary.duration_s) for summary in summaries)],
        ["On the GPU", *(_gpu_cell(summary) for summary in summaries)],
        [
            "Tokens in / out",
            *(
                f"{summary.tokens.input_tokens:,} / {summary.tokens.output_tokens:,}"
                for summary in summaries
            ),
        ],
    ]
    return rows


def _outcome_rows(sides: Sequence[ComparedConfig]) -> list[list[str]]:
    counts = [Counter(_outcome_label(task) for task in side.result.results) for side in sides]
    labels = [str(outcome) for outcome in Outcome] + [ERROR_LABEL]
    return [
        [label, *(str(count[label]) for count in counts)]
        for label in labels
        if any(count[label] for count in counts)
    ]


def _task_rows(sides: Sequence[ComparedConfig]) -> list[list[str]]:
    rows = []
    for name in _task_names(sides):
        results = [_result_for(side, name) for side in sides]
        cells = [_task_cell(result) for result in results]
        outcomes = {_outcome_label(result) for result in results}
        rows.append([name, *cells, DIFFERS_MARK if len(outcomes) > 1 else ""])
    return rows


def _task_cell(result: TaskResult | None) -> str:
    label = _outcome_label(result)
    if result is None or result.expected is None or result.outcome is None:
        return label
    return f"{label} {'✓' if result.went_as_expected else '✗'}"


def _task_names(sides: Sequence[ComparedConfig]) -> list[str]:
    names = (task.task for side in sides for task in side.result.results)
    return list(dict.fromkeys(names))


def _result_for(side: ComparedConfig, name: str) -> TaskResult | None:
    return next((task for task in side.result.results if task.task == name), None)


def _expected(sides: Sequence[ComparedConfig], name: str) -> str | None:
    for side in sides:
        result = _result_for(side, name)
        if result is not None and result.expected is not None:
            return str(result.expected)
    return None


def _outcome_label(result: TaskResult | None) -> str:
    if result is None:
        return "not run"
    return ERROR_LABEL if result.outcome is None else str(result.outcome)


def _gpu_cell(summary: EvalSummary) -> str:
    """The least of the model that was on the GPU, and how many tasks ran partly on the CPU."""
    if summary.least_on_gpu is None:
        return "n/a"
    share = f"{summary.least_on_gpu.gpu_share:.0%}"
    if summary.tasks_partly_on_cpu:
        return f"{share} (partly CPU in {len(summary.tasks_partly_on_cpu)})"
    return share


def _rate_cell(group: RateSummary) -> str:
    rate = "n/a" if group.rate is None else f"{group.rate:.1%}"
    return f"{group.as_planned}/{group.completed} ({rate})"


def _number(value: float | None, template: str) -> str:
    return "n/a" if value is None else template.format(value)


def _seconds(value: float | None) -> str:
    return "n/a" if value is None else format_duration(value)


def _table(header: list[str], rows: list[list[str]]) -> str:
    all_rows = [header, *rows]
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in all_rows
    ]
    lines.insert(1, "  ".join("-" * width for width in widths).rstrip())
    return "\n".join(lines)

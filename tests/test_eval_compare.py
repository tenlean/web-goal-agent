"""Tests for the side-by-side comparison of two eval runs (R7.5)."""

import json
from datetime import datetime
from pathlib import Path

from web_goal_agent.agent.models import Outcome
from web_goal_agent.eval.compare import ComparedConfig, format_comparison, write_comparison
from web_goal_agent.eval.runner import EvalResult, TaskResult
from web_goal_agent.providers.base import ModelMemory, TokenUsage


def task(
    name: str, outcome: Outcome | None, expected: Outcome | None = None, steps: int = 2
) -> TaskResult:
    return TaskResult(
        task=name,
        site="shop",
        goal="g",
        outcome=outcome,
        expected=expected,
        steps=steps,
        duration_s=30.0,
        tokens=TokenUsage(input_tokens=1_000, output_tokens=200),
        model_seconds=10.0,
        run_dir=Path("runs") / name,
    )


def side(label: str, model: str, tasks: tuple[TaskResult, ...]) -> ComparedConfig:
    result = EvalResult(
        started_at=datetime(2026, 12, 9),
        provider="ollama",
        model=model,
        eval_dir=Path("runs/compare") / label,
        results=tasks,
    )
    return ComparedConfig(label=label, config_file=Path(f"configs/{label}.toml"), result=result)


SIDES = (
    side(
        "qwen",
        "qwen3:8b",
        (
            task("price", Outcome.SUCCESS),
            task("cart", Outcome.FALSE_SUCCESS),
            task("fail-captcha", Outcome.BLOCKED, expected=Outcome.BLOCKED),
            task("fail-circle", Outcome.STUCK_LOOP, expected=Outcome.STUCK_LOOP),
        ),
    ),
    side(
        "llama",
        "llama3.1:8b",
        (
            task("price", Outcome.SUCCESS, steps=4),
            task("cart", None),
            task("fail-captcha", Outcome.BLOCKED, expected=Outcome.BLOCKED),
            task("fail-circle", Outcome.GAVE_UP, expected=Outcome.STUCK_LOOP),
        ),
    ),
)


def rows(text: str, first_cell: str) -> list[str]:
    """The cells after ``first_cell`` on the line that starts with it, split on spaces."""
    (line,) = [line for line in text.splitlines() if line.startswith(first_cell + " ")]
    return line.removeprefix(first_cell).split()


def test_summary_side_by_side() -> None:
    """R7.5: success rates and the designed-to-fail rate under each configuration."""
    text = format_comparison(SIDES)
    header = text.splitlines()[0].split()
    assert header == ["qwen", "llama"]
    assert "Model               ollama / qwen3:8b  ollama / llama3.1:8b" in text
    assert rows(text, "Success rate") == ["1/2", "(50.0%)", "1/1", "(100.0%)"]
    assert rows(text, "Failed as designed") == ["2/2", "(100.0%)", "1/2", "(50.0%)"]
    assert rows(text, "Errored") == ["0", "of", "4", "1", "of", "4"]
    assert rows(text, "Steps per task") == ["2.0", "2.7"]
    assert rows(text, "Model output") == ["20.0", "tokens/s", "20.0", "tokens/s"]


def test_share_of_each_model_on_the_gpu_side_by_side() -> None:
    """R7.5: a model partly on the CPU is visible next to one fully on the GPU."""
    assert rows(format_comparison(SIDES), "On the GPU") == ["n/a", "n/a"]
    full = ModelMemory(size_bytes=5_000, vram_bytes=5_000)
    partly = ModelMemory(size_bytes=6_000, vram_bytes=5_100)

    def with_memory(compared: ComparedConfig, memory: ModelMemory) -> ComparedConfig:
        tasks = tuple(
            t.model_copy(update={"model_memory": memory}) for t in compared.result.results
        )
        return compared.model_copy(
            update={"result": compared.result.model_copy(update={"results": tasks})}
        )

    text = format_comparison([with_memory(SIDES[0], full), with_memory(SIDES[1], partly)])
    assert rows(text, "On the GPU") == ["100%", "85%", "(partly", "CPU", "in", "4)"]


def test_outcome_breakdown_side_by_side() -> None:
    """R7.5: how often each outcome happened, per configuration, errored runs included."""
    text = format_comparison(SIDES)
    assert rows(text, "success") == ["1", "1"]
    assert rows(text, "stuck_loop") == ["1", "0"]
    assert rows(text, "gave_up") == ["0", "1"]
    assert rows(text, "error") == ["0", "1"]
    assert not any(line.startswith("cost_budget") for line in text.splitlines())


def test_each_task_side_by_side_with_differences_marked() -> None:
    text = format_comparison(SIDES)
    assert rows(text, "price") == ["success", "success"]
    assert rows(text, "cart") == ["false_success", "error", "*"]
    assert rows(text, "fail-captcha") == ["blocked", "✓", "blocked", "✓"]
    assert rows(text, "fail-circle") == ["stuck_loop", "✓", "gave_up", "✗", "*"]


def test_comparison_json(tmp_path: Path) -> None:
    """R7.5: comparison.json keeps both summaries and every task's outcomes."""
    data = json.loads(write_comparison(tmp_path, SIDES).read_text())
    assert [config["label"] for config in data["configs"]] == ["qwen", "llama"]
    assert data["configs"][1]["model"] == "llama3.1:8b"
    assert data["configs"][1]["summary"]["designed_to_fail"]["as_planned"] == 1
    assert data["tasks"][3] == {
        "task": "fail-circle",
        "expected": "stuck_loop",
        "outcomes": {"qwen": "stuck_loop", "llama": "gave_up"},
    }

"""Tests for `agent eval` wiring: errors, output and exit codes (R7.4, R8).

The eval run itself is replaced with a canned result here; running real
tasks is covered in test_eval_runner.py.
"""

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.fakes import FakeChatModel
from web_goal_agent.agent.models import Outcome
from web_goal_agent.cli import EXIT_ERROR, EXIT_NOT_SUCCESSFUL, app, format_task_line
from web_goal_agent.eval.runner import EvalResult, TaskResult

runner = CliRunner()

TASKS_YAML = """
- name: price
  goal: What is the price?
  start: shop/index.html
  success:
    - answer_contains: "12.50"
- name: cart
  goal: Add a mug.
  start: shop/index.html
  success:
    - answer_contains: mug
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with an agent.toml pointing at a small tasks folder."""
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "shop.yaml").write_text(TASKS_YAML)
    (tmp_path / "agent.toml").write_text(
        '[agent]\nruns_dir = "runs"\n[eval]\ntasks_dir = "tasks"\nsites_dir = "sites"\n'
        '[providers.ollama]\nmodel = "qwen3:8b"\n'
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def fake_eval(outcomes: dict[str, Outcome], expected: dict[str, Outcome] | None = None) -> Any:
    def run_eval(
        tasks: list[Any], config: Any, model: Any, eval_dir: Path, **callbacks: Any
    ) -> EvalResult:
        results = []
        for task in tasks:
            result = TaskResult(
                task=task.name,
                site=task.site,
                goal=task.goal,
                outcome=outcomes[task.name],
                expected=(expected or {}).get(task.name),
                steps=2,
                duration_s=5,
                run_dir=eval_dir / task.name,
            )
            callbacks["on_task_done"](result)
            results.append(result)
        return EvalResult(
            started_at=datetime(2026, 12, 8),
            provider=model.provider,
            model=model.model,
            eval_dir=eval_dir,
            results=tuple(results),
        )

    return run_eval


def use_fakes(monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, Outcome]) -> None:
    monkeypatch.setattr("web_goal_agent.cli.create_chat_model", lambda *a, **k: FakeChatModel([]))
    monkeypatch.setattr("web_goal_agent.cli.run_eval", fake_eval(outcomes))


def test_eval_prints_progress_report_and_saves_results(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7.4: eval reports each task, the success rate, and saves results.json."""
    use_fakes(monkeypatch, {"price": Outcome.SUCCESS, "cart": Outcome.SUCCESS})
    result = runner.invoke(app, ["eval"])

    assert result.exit_code == 0, result.output
    assert "Tasks: 2" in result.output
    assert "[1/2] price: success (2 steps, 5s)" in result.output
    assert "[2/2] cart: success (2 steps, 5s)" in result.output
    assert "Success rate: 2/2 completed (100.0%) | Errored: 0" in result.output
    saved = list((project / "runs").glob("*-eval/results.json"))
    assert len(saved) == 1
    assert f"Replay it: uv run agent replay {saved[0].parent.relative_to(project)}" in result.output


def test_eval_uses_the_eval_sampling_settings(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7.5: eval gives the local model the [eval] temperature and seed."""
    config_file = project / "agent.toml"
    config_file.write_text(
        config_file.read_text().replace("[eval]\n", "[eval]\ntemperature = 0.0\nseed = 7\n")
    )
    used: list[Any] = []

    def create(config: Any, **kwargs: Any) -> FakeChatModel:
        used.append(config.providers.ollama)
        return FakeChatModel([])

    monkeypatch.setattr("web_goal_agent.cli.create_chat_model", create)
    monkeypatch.setattr("web_goal_agent.cli.run_eval", fake_eval({"price": Outcome.SUCCESS}))
    result = runner.invoke(app, ["eval", "--task", "price"])

    assert result.exit_code == 0, result.output
    assert (used[0].temperature, used[0].seed) == (0.0, 7)


def test_eval_exit_code_flags_unsuccessful_tasks(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8: any task that isn't a success makes eval exit with code 2, for scripts and CI."""
    use_fakes(monkeypatch, {"price": Outcome.SUCCESS, "cart": Outcome.FALSE_SUCCESS})
    result = runner.invoke(app, ["eval"])
    assert result.exit_code == EXIT_NOT_SUCCESSFUL
    assert "Success rate: 1/2 completed (50.0%) | Errored: 0" in result.output


def test_eval_exit_code_is_zero_when_tasks_fail_as_designed(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7.4/R8: a task designed to fail that fails the expected way isn't a problem."""
    monkeypatch.setattr("web_goal_agent.cli.create_chat_model", lambda *a, **k: FakeChatModel([]))
    monkeypatch.setattr(
        "web_goal_agent.cli.run_eval",
        fake_eval(
            {"price": Outcome.SUCCESS, "cart": Outcome.BLOCKED}, expected={"cart": Outcome.BLOCKED}
        ),
    )
    result = runner.invoke(app, ["eval"])
    assert result.exit_code == 0, result.output
    assert "Designed to fail, failed as designed: 1/1 completed (100.0%)" in result.output


def test_eval_task_option_runs_one_task(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R8: `eval --task NAME` runs only that task."""
    use_fakes(monkeypatch, {"cart": Outcome.SUCCESS})
    result = runner.invoke(app, ["eval", "--task", "cart"])
    assert result.exit_code == 0, result.output
    assert "Tasks: 1" in result.output
    assert "[1/1] cart: success" in result.output


def test_eval_unknown_task_lists_the_real_ones(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8: a wrong --task name is an error that lists the available tasks."""
    use_fakes(monkeypatch, {})
    result = runner.invoke(app, ["eval", "--task", "nope"])
    assert result.exit_code == EXIT_ERROR
    assert "Known tasks: price, cart" in result.output


def test_eval_with_ollama_down_explains_the_fix(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9.5: the provider is checked before any task runs."""
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    result = runner.invoke(app, ["eval"])
    assert result.exit_code == EXIT_ERROR
    assert "Ollama isn't running" in result.output


def test_task_line_flags_fallback(tmp_path: Path) -> None:
    """R9.4: a task where a fallback model answered says so in the live output."""
    result = TaskResult(
        task="price",
        site="shop",
        goal="g",
        outcome=None,
        steps=0,
        duration_s=1.4,
        fallback_calls=0,
        run_dir=tmp_path,
    )
    assert format_task_line(1, 3, result) == "[1/3] price: error (0 steps, 1s)"
    with_fallback = result.model_copy(update={"outcome": Outcome.SUCCESS, "fallback_calls": 2})
    assert format_task_line(2, 3, with_fallback) == (
        "[2/3] price: success (0 steps, 1s) [fallback answered 2 calls]"
    )

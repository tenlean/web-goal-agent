"""The `replay` command (SPEC.md R6.2, R8)."""

from datetime import datetime
from pathlib import Path

from typer.testing import CliRunner

from web_goal_agent.agent.models import Outcome, RunTotals
from web_goal_agent.agent.trace import RunStatus, RunTrace, save_trace
from web_goal_agent.cli import EXIT_ERROR, app
from web_goal_agent.config import AgentConfig

runner = CliRunner()


def write_trace(run_dir: Path, outcome: Outcome = Outcome.GAVE_UP) -> None:
    trace = RunTrace(
        status=RunStatus.FINISHED,
        goal="Find the price",
        start_url="http://127.0.0.1:8000/shop/",
        provider="ollama",
        model="qwen3:8b",
        config=AgentConfig(),
        started_at=datetime(2026, 12, 9, 10, 0),
        outcome=outcome,
        totals=RunTotals.from_steps([]),
    )
    save_trace(trace, run_dir)


def test_replay_builds_a_viewer_for_a_run(tmp_path: Path) -> None:
    """R6.2/R8: `replay <run-dir>` writes replay.html in the run folder."""
    write_trace(tmp_path)
    result = runner.invoke(app, ["replay", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert result.output == f"Replay saved to {tmp_path / 'replay.html'}\n"
    assert (tmp_path / "replay.html").is_file()


def test_replay_of_an_eval_folder_builds_every_task_and_an_index(tmp_path: Path) -> None:
    write_trace(tmp_path / "price")
    write_trace(tmp_path / "cart", Outcome.SUCCESS)
    result = runner.invoke(app, ["replay", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert result.output == f"Built 2 replays. Open the index: {tmp_path / 'index.html'}\n"
    assert (tmp_path / "price" / "replay.html").is_file()
    assert (tmp_path / "cart" / "replay.html").is_file()


def test_replay_of_a_comparison_folder_builds_both_evals(tmp_path: Path) -> None:
    """R6.2/R7.5: a comparison folder gets a viewer per task and an index per configuration."""
    for label in ("qwen", "llama"):
        write_trace(tmp_path / label / "price")
    result = runner.invoke(app, ["replay", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert result.output == (
        "Built 2 replays. Open the indexes:\n"
        f"- {tmp_path / 'llama' / 'index.html'}\n- {tmp_path / 'qwen' / 'index.html'}\n"
    )
    assert (tmp_path / "qwen" / "price" / "replay.html").is_file()


def test_replay_of_a_folder_without_a_trace_explains(tmp_path: Path) -> None:
    result = runner.invoke(app, ["replay", str(tmp_path)])
    assert result.exit_code == EXIT_ERROR
    assert "isn't a run, eval or comparison folder" in result.output


def test_replay_of_a_missing_folder_is_an_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["replay", str(tmp_path / "nope")])
    assert result.exit_code == 2  # a usage error, from the argument check

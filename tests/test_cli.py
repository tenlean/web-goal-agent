"""Tests for the command-line interface (R8, M1 acceptance check)."""

import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from web_goal_agent.cli import app, apply_overrides
from web_goal_agent.config import AgentConfig

REPO_ROOT = Path(__file__).resolve().parent.parent

runner = CliRunner()


def run_agent(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the CLI in a separate process.

    Playwright's sync API allows one instance per thread, and the shared
    test browser already holds it, so commands that launch a browser run
    in a subprocess. This also exercises the real entry point end to end.
    """
    return subprocess.run(
        [sys.executable, "-m", "web_goal_agent", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_snapshot_prints_numbered_element_list(pages_url: str) -> None:
    """R1.1 / M1 acceptance: `agent snapshot <url>` prints a numbered element list."""
    result = run_agent("snapshot", f"{pages_url}/elements.html")

    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == f"URL: {pages_url}/elements.html"
    assert lines[1] == "Title: Shop"
    assert '[1] link "Home"' in lines
    assert '[5] button "Add to cart"' in lines


def test_snapshot_max_chars_flag_truncates(pages_url: str, tmp_path: Path) -> None:
    """R1.2/R1.3: --max-chars overrides the budget and --screenshot saves a PNG."""
    screenshot = tmp_path / "shot.png"
    result = run_agent(
        "snapshot", f"{pages_url}/long.html", "--max-chars", "200", "--screenshot", str(screenshot)
    )

    assert result.returncode == 0, result.stderr
    assert "snapshot truncated" in result.stdout
    assert screenshot.exists()


def test_snapshot_unreachable_url_exits_with_error() -> None:
    """A page that can't load gives a one-line error and exit code 1, not a traceback."""
    result = run_agent("snapshot", "http://127.0.0.1:1/")

    assert result.returncode == 1
    assert result.stderr.startswith("Error: Could not load http://127.0.0.1:1/")
    assert "Traceback" not in result.stderr


def test_snapshot_missing_config_exits_with_error(tmp_path: Path) -> None:
    """N2: a missing config file is reported clearly before any browser starts."""
    result = runner.invoke(
        app, ["snapshot", "http://example.invalid", "--config", str(tmp_path / "none.toml")]
    )
    assert result.exit_code == 1
    assert "Config file not found" in result.output


def test_flags_override_config() -> None:
    """N2: command-line flags take priority over agent.toml."""
    config = apply_overrides(AgentConfig(), headed=True, max_chars=123, max_steps=7)
    assert config.browser.headless is False
    assert config.observation.max_chars == 123
    assert config.agent.max_steps == 7


def test_budget_and_allowlist_flags_override_config() -> None:
    """R4/R5.1/N2: --max-seconds, --max-cost and --allow replace the config values."""
    config = apply_overrides(
        AgentConfig(),
        headed=False,
        max_chars=None,
        max_steps=None,
        max_seconds=90,
        max_cost_usd=0.25,
        allowed_domains=["shop.test", "docs.test"],
    )
    assert config.agent.max_seconds == 90
    assert config.agent.max_cost_usd == 0.25
    assert config.safety.allowed_domains == ["shop.test", "docs.test"]
    assert config.agent.max_steps == AgentConfig().agent.max_steps


def test_run_refuses_a_start_url_outside_the_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    """R5.1: a start URL the allowlist forbids is reported before any browser starts."""
    monkeypatch.chdir(REPO_ROOT)
    result = runner.invoke(
        app, ["run", "goal", "--start", "https://news.test/", "--allow", "shop.test"]
    )
    assert result.exit_code == 1
    assert (
        "The start URL's domain (news.test) is not in allowed_domains (shop.test)" in result.output
    )


def test_no_flags_leave_config_unchanged() -> None:
    """N2: without flags the config file's values are used as they are."""
    unchanged = apply_overrides(AgentConfig(), headed=False, max_chars=None, max_steps=None)
    assert unchanged == AgentConfig()

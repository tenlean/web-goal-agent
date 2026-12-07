"""Tests for loading ``agent.toml`` (SPEC.md N2)."""

from pathlib import Path

import pytest

from web_goal_agent.config import AgentConfig, ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "agent.toml"
    path.write_text(text)
    return path


def test_repository_config_is_valid() -> None:
    """N2: the agent.toml checked into the repo loads without errors."""
    config = load_config(REPO_ROOT / "agent.toml")
    assert isinstance(config, AgentConfig)


def test_values_from_file_override_defaults(tmp_path: Path) -> None:
    """N2: settings in the file replace the built-in defaults."""
    path = write_config(tmp_path, "[browser]\nheadless = false\n[observation]\nmax_chars = 500\n")
    config = load_config(path)
    assert config.browser.headless is False
    assert config.observation.max_chars == 500


def test_missing_sections_use_defaults(tmp_path: Path) -> None:
    """N2: an empty file is valid and every setting falls back to its default."""
    config = load_config(write_config(tmp_path, ""))
    assert config == AgentConfig()


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    """N2: a missing file gives a clear error naming the path."""
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")


def test_invalid_toml_raises_config_error(tmp_path: Path) -> None:
    """N2: a syntax error in the file is reported as a ConfigError."""
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(write_config(tmp_path, "[browser\n"))


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    """N2: a misspelt setting fails instead of being silently ignored."""
    with pytest.raises(ConfigError, match="invalid settings"):
        load_config(write_config(tmp_path, "[browser]\nheadles = true\n"))


def test_non_positive_budget_is_rejected(tmp_path: Path) -> None:
    """R1.2: the snapshot size budget must be positive."""
    with pytest.raises(ConfigError, match="invalid settings"):
        load_config(write_config(tmp_path, "[observation]\nmax_chars = 0\n"))

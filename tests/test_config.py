"""Tests for loading ``agent.toml`` (SPEC.md N2)."""

from pathlib import Path

import pytest

from web_goal_agent.config import (
    AgentConfig,
    AnthropicConfig,
    ConfigError,
    EvalConfig,
    OllamaConfig,
    ProvidersConfig,
    load_config,
    with_eval_sampling,
)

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


def test_repository_config_fixes_eval_sampling() -> None:
    """R7.5: eval runs use temperature 0 and a fixed seed, so comparisons are repeatable."""
    config = load_config(REPO_ROOT / "agent.toml")
    assert config.eval.temperature == 0
    assert config.eval.seed == 42


def test_eval_sampling_is_applied_to_the_local_model_only() -> None:
    """R7.5/R9.6: [eval] sampling goes to Ollama; Claude takes no temperature or seed."""
    config = AgentConfig(
        eval=EvalConfig(temperature=0.0, seed=7),
        providers=ProvidersConfig(
            ollama=OllamaConfig(model="qwen3:8b", temperature=0.8),
            anthropic=AnthropicConfig(model="claude-opus-5-5"),
        ),
    )
    applied = with_eval_sampling(config).providers
    assert applied.ollama is not None
    assert (applied.ollama.temperature, applied.ollama.seed) == (0.0, 7)
    assert applied.anthropic == config.providers.anthropic


def test_unset_eval_sampling_keeps_the_model_defaults() -> None:
    config = AgentConfig(providers=ProvidersConfig(ollama=OllamaConfig(model="qwen3:8b")))
    applied = with_eval_sampling(config).providers.ollama
    assert applied is not None
    assert (applied.temperature, applied.seed) == (None, None)
    assert with_eval_sampling(AgentConfig()) == AgentConfig()

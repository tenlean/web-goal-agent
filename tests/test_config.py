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
    merge_tables,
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
    """R7.5: eval runs use a fixed temperature and seed, so comparisons are repeatable."""
    config = load_config(REPO_ROOT / "agent.toml")
    assert config.eval.temperature == 0.6
    assert config.eval.seed == 42
    # eval --compare lets a GPU above 85°C cool for 10 minutes before the next half.
    assert (config.eval.cooldown_above_c, config.eval.cooldown_s) == (85, 600)
    # A fixed port keeps page URLs, and so prompts, the same from run to run.
    assert config.eval.port == 8765
    # Each eval starts with the model unloaded, so no cached prompt carries over.
    assert config.eval.unload_model is True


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


def test_overlay_merges_tables_and_its_values_win(tmp_path: Path) -> None:
    """R7.5: a comparison config changes only what it sets; the rest comes from agent.toml."""
    base = write_config(
        tmp_path,
        '[agent]\nmax_steps = 7\n[providers.ollama]\nmodel = "qwen3:8b"\ncontext_tokens = 4096\n',
    )
    overlay = tmp_path / "llama.toml"
    overlay.write_text('[providers.ollama]\nmodel = "llama3.1:8b"\nthink = false\n')
    config = load_config(base, overlay)
    assert config.agent.max_steps == 7
    assert config.providers.ollama == OllamaConfig(
        model="llama3.1:8b", think=False, context_tokens=4096
    )


def test_bad_overlay_names_both_files(tmp_path: Path) -> None:
    base = write_config(tmp_path, '[providers.ollama]\nmodel = "qwen3:8b"\n')
    overlay = tmp_path / "bad.toml"
    overlay.write_text("[agent]\nmax_steps = 0\n")
    with pytest.raises(ConfigError, match=r"agent\.toml with .*bad\.toml has invalid settings"):
        load_config(base, overlay)
    with pytest.raises(ConfigError, match="not found"):
        load_config(base, tmp_path / "missing.toml")


@pytest.mark.parametrize("overlay", sorted((REPO_ROOT / "configs").glob("*.toml")), ids=str)
def test_repository_comparison_configs_are_valid(overlay: Path) -> None:
    """R7.5: each comparison config in configs/ loads on top of agent.toml, on a local model."""
    config = load_config(REPO_ROOT / "agent.toml", overlay)
    assert config.model.provider == "ollama"
    assert config.providers.ollama is not None
    assert config.providers.ollama.model in overlay.read_text()


def test_merge_replaces_values_that_are_not_tables() -> None:
    assert merge_tables({"a": {"b": 1, "c": [1]}, "d": 1}, {"a": {"c": [2]}, "d": {"e": 1}}) == {
        "a": {"b": 1, "c": [2]},
        "d": {"e": 1},
    }

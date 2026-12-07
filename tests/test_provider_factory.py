"""Tests for choosing a provider from config and flags (R9.1, R9.2)."""

import re
from pathlib import Path

import pytest

from web_goal_agent.config import AgentConfig, ConfigError, load_config
from web_goal_agent.providers.anthropic_provider import AnthropicChatModel
from web_goal_agent.providers.factory import create_chat_model
from web_goal_agent.providers.ollama_provider import OllamaChatModel

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src" / "web_goal_agent"
CONFIG = load_config(REPO_ROOT / "agent.toml")


def test_default_provider_comes_from_config() -> None:
    """R9.2: with no flags, the provider and model are the ones in agent.toml."""
    model = create_chat_model(CONFIG)
    assert isinstance(model, OllamaChatModel)
    assert model.model == "qwen3:8b"


def test_provider_and_model_can_be_overridden() -> None:
    """R9.2: switching provider or model is a flag, not a code change."""
    model = create_chat_model(CONFIG, provider="anthropic", model="claude-sonnet-5-5")
    assert isinstance(model, AnthropicChatModel)
    assert model.model == "claude-sonnet-5-5"


def test_missing_provider_section_is_a_config_error() -> None:
    """R9.5: selecting a provider with no config section explains what to add."""
    with pytest.raises(ConfigError, match=r"Add a \[providers.anthropic\] section"):
        create_chat_model(AgentConfig(), provider="anthropic")


def test_unknown_provider_is_a_config_error() -> None:
    """R9.2: an unknown provider name lists the valid ones."""
    with pytest.raises(ConfigError, match="anthropic, ollama"):
        create_chat_model(CONFIG, provider="openai")


def test_only_provider_modules_import_provider_sdks() -> None:
    """R9.1: nothing outside the provider modules imports a provider SDK."""
    allowed = {
        "anthropic": SRC / "providers" / "anthropic_provider.py",
        "ollama": SRC / "providers" / "ollama_provider.py",
    }
    for path in SRC.rglob("*.py"):
        source = path.read_text()
        for sdk, allowed_path in allowed.items():
            if re.search(rf"^\s*(import|from)\s+{sdk}\b", source, re.MULTILINE):
                assert path == allowed_path, f"{path} imports {sdk}"

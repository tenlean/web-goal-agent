"""Build the configured ChatModel, so switching provider is a config change (SPEC.md R9.2)."""

from web_goal_agent.config import AgentConfig, ConfigError
from web_goal_agent.providers.anthropic_provider import AnthropicChatModel
from web_goal_agent.providers.base import ChatModel
from web_goal_agent.providers.ollama_provider import OllamaChatModel

PROVIDER_NAMES = ("anthropic", "ollama")


def create_chat_model(
    config: AgentConfig, provider: str | None = None, model: str | None = None
) -> ChatModel:
    """The provider named by ``provider`` (or ``[model] provider``), optionally with
    its model name replaced by ``model``. Raises ConfigError if it isn't configured."""
    name = provider or config.model.provider
    if name == "anthropic":
        anthropic_config = config.providers.anthropic
        if anthropic_config is None:
            raise _missing_section(name)
        if model is not None:
            anthropic_config = anthropic_config.model_copy(update={"model": model})
        return AnthropicChatModel(anthropic_config, config.pricing)
    if name == "ollama":
        ollama_config = config.providers.ollama
        if ollama_config is None:
            raise _missing_section(name)
        if model is not None:
            ollama_config = ollama_config.model_copy(update={"model": model})
        return OllamaChatModel(ollama_config)
    raise ConfigError(f'Unknown provider "{name}". Choose one of: {", ".join(PROVIDER_NAMES)}.')


def _missing_section(name: str) -> ConfigError:
    return ConfigError(
        f'Provider "{name}" is not configured. Add a [providers.{name}] section with a '
        "`model` to agent.toml."
    )

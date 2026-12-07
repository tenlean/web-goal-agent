"""Tests for the provider-neutral interface and cost accounting (R9.1, R9.4)."""

from pathlib import Path

import pytest

from tests.fakes import FakeChatModel, tool
from web_goal_agent.config import ModelPrice, load_config
from web_goal_agent.providers.base import ChatModel, ChatRequest, TokenUsage
from web_goal_agent.providers.pricing import cost_usd

REPO_ROOT = Path(__file__).resolve().parent.parent
PRICE = ModelPrice(
    input_per_mtok=4.0, output_per_mtok=20.0, cache_read_per_mtok=0.2, cache_write_per_mtok=5.0
)


def test_cost_combines_all_token_types() -> None:
    """R9.4: cost adds input, output, cache-read and cache-write tokens at their prices."""
    tokens = TokenUsage(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_input_tokens=500_000,
        cache_creation_input_tokens=200_000,
    )
    assert cost_usd(tokens, PRICE) == pytest.approx(4.0 + 2.0 + 0.1 + 1.0)


def test_cost_is_unknown_without_a_price() -> None:
    """R9.4: a model missing from [pricing] gets cost None, not a guessed number."""
    assert cost_usd(TokenUsage(input_tokens=10), None) is None


def test_token_usage_adds_up() -> None:
    """R9.4: run totals are the sum of per-call token counts."""
    total = TokenUsage(input_tokens=1, output_tokens=2) + TokenUsage(
        input_tokens=3, cache_read_input_tokens=4
    )
    assert total == TokenUsage(input_tokens=4, output_tokens=2, cache_read_input_tokens=4)


def test_repository_config_prices_the_default_claude_model() -> None:
    """R9.4: agent.toml has a price for every Claude model it can use or fall back to."""
    pricing = load_config(REPO_ROOT / "agent.toml").pricing
    assert {"claude-opus-5-5", "claude-opus-5", "claude-opus-4-8"} <= pricing.keys()


def test_fake_model_satisfies_the_chat_model_interface() -> None:
    """R9.1: anything with the ChatModel methods can drive the agent, including test fakes."""
    model: ChatModel = FakeChatModel(replies=[tool("back")])
    response = model.chat(ChatRequest(system="s", user_text="u", tools=()))
    assert response.tool_call == tool("back")
    assert response.call.served_model == "fake-model"
    assert response.call.fallback_used is False

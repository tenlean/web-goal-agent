"""Turn token counts into dollars using the prices in agent.toml (SPEC.md R9.4)."""

from web_goal_agent.config import ModelPrice
from web_goal_agent.providers.base import TokenUsage

TOKENS_PER_MILLION = 1_000_000


def cost_usd(tokens: TokenUsage, price: ModelPrice | None) -> float | None:
    """Dollar cost of ``tokens`` at ``price``, or None if the price isn't known."""
    if price is None:
        return None
    return (
        tokens.input_tokens * price.input_per_mtok
        + tokens.output_tokens * price.output_per_mtok
        + tokens.cache_read_input_tokens * price.cache_read_per_mtok
        + tokens.cache_creation_input_tokens * price.cache_write_per_mtok
    ) / TOKENS_PER_MILLION

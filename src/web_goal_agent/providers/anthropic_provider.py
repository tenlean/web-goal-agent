"""Claude through the Anthropic API (SPEC.md R9).

This is the only module that imports the ``anthropic`` SDK. It turns a
ChatRequest into one Messages API call and the reply back into a
ChatResponse.

API details that shape this code (see docs/decisions/004):

- Claude Opus 5.5 rejects forced tool choice, so we use ``tool_choice:
  auto`` with ``disable_parallel_tool_use`` (at most one action per step),
  ``strict`` tool schemas, and a system prompt telling the model to always
  call exactly one tool. A reply without a tool call is handled by the loop.
- Thinking is always on for this model; ``display: summarized`` returns a
  short readable summary we keep as the step's reasoning.
- With ``refusal_fallback`` on, a request declined by a safety classifier is
  re-run server-side on Anthropic's default fallback model. The reply then
  comes from a different model, which we record (``served_model``,
  ``fallback_used``) and price separately.
- No sampling settings are sent: current Claude models reject
  ``temperature``, and the API has no seed, so the eval's temperature and
  seed apply to local models only.
"""

import base64
import time
from typing import Any

import anthropic
from anthropic.types.beta import BetaMessage

from web_goal_agent.config import AnthropicConfig, ModelPrice
from web_goal_agent.providers.base import (
    ChatRequest,
    ChatResponse,
    ModelCall,
    ModelMemory,
    ProviderError,
    ProviderUnavailableError,
    TokenUsage,
    ToolCall,
)
from web_goal_agent.providers.pricing import cost_usd

PROVIDER_NAME = "anthropic"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

MISSING_CREDENTIALS_HELP = (
    "No Anthropic credentials found. Set ANTHROPIC_API_KEY in your environment "
    "(see .env.example), or run with --provider ollama to use a local model."
)


class AnthropicChatModel:
    """ChatModel backed by the Anthropic Messages API."""

    def __init__(
        self,
        config: AnthropicConfig,
        pricing: dict[str, ModelPrice],
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self._config = config
        self._pricing = pricing
        self._client = client or anthropic.Anthropic(timeout=config.timeout_s)

    @property
    def provider(self) -> str:
        return PROVIDER_NAME

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def accepts_images(self) -> bool:
        return self._config.send_screenshot

    def check_available(self) -> None:
        """Look the model up (free, no tokens) to check credentials and the model name."""
        try:
            self._client.models.retrieve(self.model)
        except TypeError as error:
            if not _is_missing_credentials(error):
                raise
            raise ProviderUnavailableError(MISSING_CREDENTIALS_HELP) from error
        except anthropic.AuthenticationError as error:
            raise ProviderUnavailableError(
                "The Anthropic API rejected the credentials. Check that ANTHROPIC_API_KEY "
                "is a valid, active key."
            ) from error
        except anthropic.NotFoundError as error:
            raise ProviderUnavailableError(
                f'Anthropic has no model called "{self.model}". Check `model` under '
                "[providers.anthropic] in agent.toml, or the --model flag."
            ) from error
        except anthropic.APIConnectionError as error:
            raise ProviderUnavailableError(
                "Could not reach the Anthropic API. Check your internet connection."
            ) from error

    def chat(self, request: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        try:
            message = self._client.beta.messages.create(
                **build_request_params(request, self._config)
            )
        except TypeError as error:
            if not _is_missing_credentials(error):
                raise
            raise ProviderUnavailableError(MISSING_CREDENTIALS_HELP) from error
        except anthropic.APIError as error:
            raise ProviderError(f"Anthropic API call failed: {error}") from error
        latency_ms = round((time.perf_counter() - started) * 1000)
        return parse_message(message, self.model, self._pricing, latency_ms)

    def unload(self) -> None:
        """Nothing to free: the model runs on Anthropic's servers."""

    def memory_use(self) -> ModelMemory | None:
        return None


def build_request_params(request: ChatRequest, config: AnthropicConfig) -> dict[str, Any]:
    """The keyword arguments for ``client.beta.messages.create``."""
    content: list[dict[str, Any]] = []
    if request.image_png is not None and config.send_screenshot:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(request.image_png).decode("ascii"),
                },
            }
        )
    content.append({"type": "text", "text": request.user_text})

    params: dict[str, Any] = {
        "model": config.model,
        "max_tokens": config.max_tokens,
        # Tools and the system prompt never change between steps, so they're
        # cached as one prefix (tools are rendered before the system prompt).
        "system": [
            {"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}
        ],
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
                "strict": True,
            }
            for tool in request.tools
        ],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": config.effort},
        "messages": [{"role": "user", "content": content}],
    }
    if config.refusal_fallback:
        params["betas"] = [FALLBACK_BETA]
        params["fallbacks"] = "default"
    return params


def parse_message(
    message: BetaMessage,
    requested_model: str,
    pricing: dict[str, ModelPrice],
    latency_ms: int,
) -> ChatResponse:
    """Convert an API reply into a ChatResponse, including who served it and what it cost."""
    tool_call: ToolCall | None = None
    text_parts: list[str] = []
    for block in message.content:
        if block.type == "tool_use" and tool_call is None:
            tool_call = ToolCall(name=block.name, arguments=dict(block.input))
        elif block.type == "thinking" and block.thinking:
            text_parts.append(block.thinking)
        elif block.type == "text" and block.text:
            text_parts.append(block.text)

    tokens, cost = _tokens_and_cost(message, requested_model, pricing)
    iterations = message.usage.iterations or []
    return ChatResponse(
        tool_call=tool_call,
        text="\n".join(text_parts),
        refused=message.stop_reason == "refusal",
        call=ModelCall(
            provider=PROVIDER_NAME,
            requested_model=requested_model,
            served_model=message.model,
            fallback_used=any(item.type == "fallback_message" for item in iterations),
            tokens=tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
        ),
    )


def _tokens_and_cost(
    message: BetaMessage, requested_model: str, pricing: dict[str, ModelPrice]
) -> tuple[TokenUsage, float | None]:
    """Total tokens and dollar cost, pricing each attempt at its own model.

    When a fallback happens, ``usage.iterations`` lists each attempt (the
    declined one and the fallback) with its model and tokens. Without
    iterations, the top-level usage belongs to ``message.model``.
    """
    usage = message.usage
    attempts = [
        (item.model or requested_model, _token_usage(item))
        for item in usage.iterations or []
        if item.type in ("message", "fallback_message")
    ]
    if not attempts:
        attempts = [(message.model, _token_usage(usage))]

    total = sum((tokens for _, tokens in attempts), TokenUsage())
    costs = [cost_usd(tokens, pricing.get(model)) for model, tokens in attempts]
    total_cost = (
        None if any(cost is None for cost in costs) else sum(c for c in costs if c is not None)
    )
    return total, total_cost


def _token_usage(usage: Any) -> TokenUsage:
    return TokenUsage(
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cache_read_input_tokens=usage.cache_read_input_tokens or 0,
        cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
    )


def _is_missing_credentials(error: TypeError) -> bool:
    """The SDK raises TypeError when it finds no credentials; any other TypeError is a bug."""
    return "Could not resolve authentication method" in str(error)

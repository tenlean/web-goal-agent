"""Tests for the Anthropic provider, using SDK objects built locally (no API calls)."""

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage

from web_goal_agent.config import AnthropicConfig, ModelPrice
from web_goal_agent.providers.anthropic_provider import (
    FALLBACK_BETA,
    AnthropicChatModel,
    build_request_params,
    parse_message,
)
from web_goal_agent.providers.base import (
    ChatRequest,
    ProviderError,
    ProviderUnavailableError,
    TokenUsage,
    ToolCall,
    ToolSpec,
)

CONFIG = AnthropicConfig(model="claude-opus-5-5")
PRICING = {
    "claude-opus-5-5": ModelPrice(
        input_per_mtok=4, output_per_mtok=20, cache_read_per_mtok=0.2, cache_write_per_mtok=5
    ),
    "claude-opus-4-8": ModelPrice(
        input_per_mtok=5, output_per_mtok=25, cache_read_per_mtok=0.5, cache_write_per_mtok=6.25
    ),
}
TOOL = ToolSpec(name="click", description="Click", input_schema={"type": "object"})
REQUEST = ChatRequest(system="Be careful.", user_text="Goal: buy a mug", tools=(TOOL,))


def usage_entry(kind: str, model: str, input_tokens: int, output_tokens: int) -> dict[str, Any]:
    return {
        "type": kind,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def message(
    content: list[dict[str, Any]],
    *,
    model: str = "claude-opus-5-5",
    stop_reason: str = "tool_use",
    usage: dict[str, Any] | None = None,
) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": model,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "content": content,
            "usage": usage
            or {
                "input_tokens": 1_000,
                "output_tokens": 100,
                "cache_read_input_tokens": 2_000,
                "cache_creation_input_tokens": 0,
            },
        }
    )


def test_request_uses_strict_tools_and_one_action_per_step() -> None:
    """R2.1/R9.1: tools are strict, at most one tool call, and the tool choice isn't forced."""
    params = build_request_params(REQUEST, CONFIG)
    assert params["model"] == "claude-opus-5-5"
    assert params["tools"] == [
        {
            "name": "click",
            "description": "Click",
            "input_schema": {"type": "object"},
            "strict": True,
        }
    ]
    assert params["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert params["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert params["output_config"] == {"effort": "medium"}


def test_system_prompt_is_cached() -> None:
    """R9.4: the unchanging system prompt (and the tools before it) is marked for caching."""
    params = build_request_params(REQUEST, CONFIG)
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_refusal_fallback_is_opt_in_by_config() -> None:
    """R9.2: the fallback beta is sent only when refusal_fallback is on."""
    on = build_request_params(REQUEST, CONFIG)
    assert on["betas"] == [FALLBACK_BETA]
    assert on["fallbacks"] == "default"
    off = build_request_params(REQUEST, CONFIG.model_copy(update={"refusal_fallback": False}))
    assert "betas" not in off
    assert "fallbacks" not in off


def test_screenshot_sent_only_when_enabled() -> None:
    """R9.3: screenshots go to the model only if send_screenshot is on."""
    with_image = REQUEST.model_copy(update={"image_png": b"\x89PNG"})
    off = build_request_params(with_image, CONFIG)
    assert [block["type"] for block in off["messages"][0]["content"]] == ["text"]
    on = build_request_params(with_image, CONFIG.model_copy(update={"send_screenshot": True}))
    assert [block["type"] for block in on["messages"][0]["content"]] == ["image", "text"]


def test_reply_with_tool_call_is_parsed() -> None:
    """R9.1/R9.4: the tool call, reasoning summary, tokens and cost are all recorded."""
    reply = message(
        [
            {"type": "thinking", "thinking": "The search box is [2].", "signature": "s"},
            {"type": "tool_use", "id": "t1", "name": "click", "input": {"element_id": 2}},
        ]
    )
    response = parse_message(reply, "claude-opus-5-5", PRICING, latency_ms=850)

    assert response.tool_call == ToolCall(name="click", arguments={"element_id": 2})
    assert response.text == "The search box is [2]."
    assert response.call.served_model == "claude-opus-5-5"
    assert response.call.fallback_used is False
    assert response.call.tokens == TokenUsage(
        input_tokens=1_000, output_tokens=100, cache_read_input_tokens=2_000
    )
    # 1000 * $4 + 100 * $20 + 2000 * $0.20, per million tokens.
    assert response.call.cost_usd == pytest.approx(0.0064)
    assert response.call.latency_ms == 850


def test_fallback_reply_records_the_model_that_served_it() -> None:
    """R9.4: when a fallback model answers, the step says so and each attempt is priced
    at its own model."""
    reply = message(
        [{"type": "tool_use", "id": "t1", "name": "back", "input": {}}],
        model="claude-opus-4-8",
        usage={
            "input_tokens": 1_200,
            "output_tokens": 50,
            "iterations": [
                usage_entry("message", "claude-opus-5-5", 1_000, 0),
                usage_entry("fallback_message", "claude-opus-4-8", 1_000, 50),
            ],
        },
    )
    response = parse_message(reply, "claude-opus-5-5", PRICING, latency_ms=1)

    assert response.call.requested_model == "claude-opus-5-5"
    assert response.call.served_model == "claude-opus-4-8"
    assert response.call.fallback_used is True
    assert response.call.tokens == TokenUsage(input_tokens=2_000, output_tokens=50)
    # Declined attempt at Opus 5.5 prices, plus the fallback at Opus 4.8 prices.
    assert response.call.cost_usd == pytest.approx(0.004 + 0.005 + 0.00125)


def test_unpriced_fallback_model_makes_cost_unknown() -> None:
    """R9.4: if any model in the call has no price, the cost is None rather than too low."""
    reply = message(
        [],
        model="claude-opus-5",
        stop_reason="end_turn",
        usage={
            "input_tokens": 10,
            "output_tokens": 1,
            "iterations": [usage_entry("fallback_message", "claude-opus-5", 10, 1)],
        },
    )
    assert parse_message(reply, "claude-opus-5-5", PRICING, latency_ms=1).call.cost_usd is None


def test_refusal_and_text_only_replies_have_no_tool_call() -> None:
    """R2.3: a refusal or a text-only reply has no tool call, which the loop handles."""
    refused = parse_message(
        message([], stop_reason="refusal"), "claude-opus-5-5", PRICING, latency_ms=1
    )
    assert refused.refused is True
    assert refused.tool_call is None
    chatty = parse_message(
        message([{"type": "text", "text": "I think..."}], stop_reason="end_turn"),
        "claude-opus-5-5",
        PRICING,
        latency_ms=1,
    )
    assert chatty.tool_call is None
    assert chatty.text == "I think..."


def status_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    request = httpx2.Request("GET", "https://api.anthropic.com/v1/models/x")
    return cls("error", response=httpx2.Response(status, request=request), body=None)


def client_raising(error: Exception) -> Any:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error

    return SimpleNamespace(
        models=SimpleNamespace(retrieve=fail),
        beta=SimpleNamespace(messages=SimpleNamespace(create=fail)),
    )


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (
            TypeError("Could not resolve authentication method. Expected one of api_key"),
            "Set ANTHROPIC_API_KEY",
        ),
        (status_error(anthropic.AuthenticationError, 401), "rejected the credentials"),
        (status_error(anthropic.NotFoundError, 404), 'no model called "claude-opus-5-5"'),
        (
            anthropic.APIConnectionError(request=httpx2.Request("GET", "https://x")),
            "Could not reach",
        ),
    ],
)
def test_unavailable_provider_explains_the_fix(error: Exception, expected_message: str) -> None:
    """R9.5: each way Claude can be unavailable gives a message saying what to do."""
    model = AnthropicChatModel(CONFIG, PRICING, client=client_raising(error))
    with pytest.raises(ProviderUnavailableError, match=expected_message):
        model.check_available()


def test_unrelated_type_errors_are_not_hidden() -> None:
    """R9.5: only the SDK's missing-credentials TypeError is translated; real bugs surface."""
    model = AnthropicChatModel(CONFIG, PRICING, client=client_raising(TypeError("bug")))
    with pytest.raises(TypeError, match="bug"):
        model.check_available()


def test_api_failure_during_chat_is_a_provider_error() -> None:
    """R9.5: a failed call mid-run raises ProviderError with the API's reason."""
    model = AnthropicChatModel(
        CONFIG, PRICING, client=client_raising(status_error(anthropic.InternalServerError, 500))
    )
    with pytest.raises(ProviderError, match="Anthropic API call failed"):
        model.chat(REQUEST)


def test_successful_chat_goes_through_the_client() -> None:
    """R9.1: chat sends the built params and parses the reply."""
    sent: dict[str, Any] = {}

    def create(**params: Any) -> BetaMessage:
        sent.update(params)
        return message(
            [{"type": "tool_use", "id": "t", "name": "click", "input": {"element_id": 1}}]
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    response = AnthropicChatModel(CONFIG, PRICING, client=client).chat(REQUEST)  # type: ignore[arg-type]

    assert sent["model"] == "claude-opus-5-5"
    assert response.tool_call == ToolCall(name="click", arguments={"element_id": 1})


def test_hosted_model_has_nothing_to_unload_or_measure() -> None:
    """Unloading and GPU memory are for local models; Claude needs neither, and no call is made."""
    model = AnthropicChatModel(CONFIG, PRICING, client=SimpleNamespace())  # type: ignore[arg-type]
    model.unload()
    assert model.memory_use() is None

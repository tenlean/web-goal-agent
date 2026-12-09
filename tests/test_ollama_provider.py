"""Tests for the Ollama provider, using local fakes and a closed port (no model runs)."""

from types import SimpleNamespace
from typing import Any

import httpx
import ollama
import pytest

from web_goal_agent.config import OllamaConfig
from web_goal_agent.providers.base import (
    ChatRequest,
    ProviderError,
    ProviderUnavailableError,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from web_goal_agent.providers.ollama_provider import (
    OllamaChatModel,
    build_messages,
    build_options,
    build_tools,
    parse_chat_response,
)

CONFIG = OllamaConfig(model="qwen3:8b")
TOOL = ToolSpec(name="click", description="Click", input_schema={"type": "object"})
REQUEST = ChatRequest(system="Be careful.", user_text="Goal: buy a mug", tools=(TOOL,))


def chat_response(message: dict[str, Any]) -> ollama.ChatResponse:
    return ollama.ChatResponse.model_validate(
        {
            "model": "qwen3:8b",
            "done": True,
            "prompt_eval_count": 1_500,
            "eval_count": 80,
            "message": {"role": "assistant", "content": "", **message},
        }
    )


def test_tools_use_function_format() -> None:
    """R9.1: tools are sent in Ollama's function-calling format."""
    assert build_tools(REQUEST) == [
        {
            "type": "function",
            "function": {"name": "click", "description": "Click", "parameters": {"type": "object"}},
        }
    ]


def test_screenshot_sent_only_when_enabled() -> None:
    """R9.3: images are optional for local models and off by default."""
    with_image = REQUEST.model_copy(update={"image_png": b"\x89PNG"})
    assert "images" not in build_messages(with_image, CONFIG)[1]
    on = build_messages(with_image, CONFIG.model_copy(update={"send_screenshot": True}))
    assert len(on[1]["images"]) == 1


def test_reply_with_tool_calls_keeps_the_first() -> None:
    """R2.1/R9.4: one action per step; tokens and zero cost are recorded."""
    response = parse_chat_response(
        chat_response(
            {
                "thinking": "Search first.",
                "tool_calls": [
                    {
                        "function": {
                            "name": "type",
                            "arguments": {"element_id": 2, "text": "mug", "submit": True},
                        }
                    },
                    {"function": {"name": "click", "arguments": {"element_id": 3}}},
                ],
            }
        ),
        "qwen3:8b",
        latency_ms=2_000,
    )
    assert response.tool_call == ToolCall(
        name="type", arguments={"element_id": 2, "text": "mug", "submit": True}
    )
    assert response.text == "Search first."
    assert response.call.provider == "ollama"
    assert response.call.served_model == "qwen3:8b"
    assert response.call.fallback_used is False
    assert response.call.tokens == TokenUsage(input_tokens=1_500, output_tokens=80)
    assert response.call.cost_usd == 0.0


def test_text_only_reply_has_no_tool_call() -> None:
    """R2.3: a reply without a tool call is passed on for the loop to handle."""
    response = parse_chat_response(chat_response({"content": "I will click."}), "qwen3:8b", 1)
    assert response.tool_call is None
    assert response.text == "I will click."


def test_ollama_not_running_explains_the_fix() -> None:
    """R9.5: a closed port gives a message saying to start Ollama."""
    model = OllamaChatModel(CONFIG, client=ollama.Client(host="http://127.0.0.1:1"))
    with pytest.raises(ProviderUnavailableError, match="Ollama isn't running"):
        model.check_available()


def test_model_not_pulled_explains_the_fix() -> None:
    """R9.5: a missing model tells the user the exact `ollama pull` command."""

    def show(model: str) -> None:
        raise ollama.ResponseError(f"model '{model}' not found", status_code=404)

    model = OllamaChatModel(CONFIG, client=SimpleNamespace(show=show))  # type: ignore[arg-type]
    with pytest.raises(ProviderUnavailableError, match="ollama pull qwen3:8b"):
        model.check_available()


def test_call_failure_is_a_provider_error() -> None:
    """R9.5: a failed chat call mid-run raises ProviderError."""

    def chat(**kwargs: Any) -> None:
        raise ollama.ResponseError("out of memory", status_code=500)

    model = OllamaChatModel(CONFIG, client=SimpleNamespace(chat=chat))  # type: ignore[arg-type]
    with pytest.raises(ProviderError, match="out of memory"):
        model.chat(REQUEST)


def test_timeout_is_a_provider_error_that_says_what_to_do() -> None:
    """R9.5: a model too slow to answer is a provider failure, not an unexpected crash."""

    def chat(**kwargs: Any) -> None:
        raise httpx.ReadTimeout("timed out")

    model = OllamaChatModel(CONFIG, client=SimpleNamespace(chat=chat))  # type: ignore[arg-type]
    with pytest.raises(ProviderError, match=r"didn't answer within 300s.*timeout_s"):
        model.chat(REQUEST)


def test_other_http_errors_are_provider_errors() -> None:
    """R9.5: a dropped connection mid-call is reported as a provider failure."""

    def chat(**kwargs: Any) -> None:
        raise httpx.RemoteProtocolError("Server disconnected")

    model = OllamaChatModel(CONFIG, client=SimpleNamespace(chat=chat))  # type: ignore[arg-type]
    with pytest.raises(ProviderError, match="Server disconnected"):
        model.chat(REQUEST)


def test_chat_sends_think_and_context_settings() -> None:
    """R9.2: thinking and context size come from config."""
    sent: dict[str, Any] = {}

    def chat(**kwargs: Any) -> ollama.ChatResponse:
        sent.update(kwargs)
        return chat_response({"tool_calls": [{"function": {"name": "back", "arguments": {}}}]})

    model = OllamaChatModel(CONFIG, client=SimpleNamespace(chat=chat))  # type: ignore[arg-type]
    response = model.chat(REQUEST)
    assert sent["think"] is True
    assert sent["options"] == {"num_ctx": 8_192}
    assert response.tool_call == ToolCall(name="back", arguments={})


def test_temperature_and_seed_are_sent_when_set() -> None:
    """R7.5: a fixed temperature and seed make the model's choices repeatable."""
    assert build_options(CONFIG.model_copy(update={"temperature": 0.0, "seed": 42})) == {
        "num_ctx": 8_192,
        "temperature": 0.0,
        "seed": 42,
    }

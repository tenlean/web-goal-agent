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


# What Ollama's /api/ps reported while another project ran llama3.1:8b partly on the CPU.
PS_PARTLY_ON_GPU = {
    "models": [
        {
            "name": "llama3.1:8b",
            "model": "llama3.1:8b",
            "size": 6_187_972_033,
            "size_vram": 5_332_522_762,
            "digest": "46e0c10c",
            "details": {"family": "llama", "parameter_size": "8.0B"},
            "expires_at": "2026-12-09T22:37:55+08:00",
            "context_length": 8192,
        }
    ]
}


class FakePsClient:
    """Answers ps() with a fixed list of loaded models and records generate() calls."""

    def __init__(self, ps: dict[str, Any]) -> None:
        self._ps = ollama.ProcessResponse.model_validate(ps)
        self.generated: list[dict[str, Any]] = []

    def ps(self) -> ollama.ProcessResponse:
        return self._ps

    def generate(self, **kwargs: Any) -> None:
        self.generated.append(kwargs)


def llama(client: FakePsClient, name: str = "llama3.1:8b") -> OllamaChatModel:
    config = OllamaConfig(model=name)
    return OllamaChatModel(config, client=client)  # type: ignore[arg-type]


def test_memory_use_reports_how_much_of_the_model_is_on_the_gpu() -> None:
    """R7.4: a model partly on the CPU shows up as less than 100% on the GPU."""
    memory = llama(FakePsClient(PS_PARTLY_ON_GPU)).memory_use()
    assert memory is not None
    assert memory.size_bytes == 6_187_972_033
    assert memory.vram_bytes == 5_332_522_762
    assert not memory.fully_on_gpu
    assert memory.describe() == "86% on the GPU (5.3 of 6.2 GB)"


def test_memory_use_matches_a_name_without_a_tag() -> None:
    """A model configured as "llama3.1" is listed by Ollama as "llama3.1:latest"."""
    ps = {"models": [{**PS_PARTLY_ON_GPU["models"][0], "model": "llama3.1:latest"}]}
    assert llama(FakePsClient(ps), name="llama3.1").memory_use() is not None


def test_memory_use_is_none_when_the_model_is_not_loaded() -> None:
    assert llama(FakePsClient(PS_PARTLY_ON_GPU), name="qwen3:8b").memory_use() is None


def test_memory_use_is_none_when_ollama_cannot_be_reached() -> None:
    model = OllamaChatModel(CONFIG, client=ollama.Client(host="http://127.0.0.1:1"))
    assert model.memory_use() is None


def test_unload_asks_ollama_to_drop_a_loaded_model() -> None:
    """R7.5: unloading (keep_alive=0, no prompt) clears the model and its prompt cache."""
    client = FakePsClient(PS_PARTLY_ON_GPU)
    llama(client).unload()
    assert client.generated == [{"model": "llama3.1:8b", "keep_alive": 0}]


def test_unload_leaves_a_model_that_is_not_loaded_alone() -> None:
    """Asking Ollama to unload a model it hasn't loaded must not load it first."""
    client = FakePsClient(PS_PARTLY_ON_GPU)
    llama(client, name="qwen3:8b").unload()
    assert client.generated == []


def test_unload_failure_is_a_provider_error() -> None:
    model = OllamaChatModel(CONFIG, client=ollama.Client(host="http://127.0.0.1:1"))
    with pytest.raises(ProviderError, match="Couldn't unload qwen3:8b"):
        model.unload()

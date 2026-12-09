"""A local model served by Ollama (SPEC.md R9).

This is the only module that imports the ``ollama`` SDK (and ``httpx``, the
HTTP library under it, whose timeouts the SDK lets through). Ollama has no
equivalent of tool_choice, so a reply may have no tool call (the loop
handles that) or several (we take the first; the agent acts once per step).
Local models cost nothing, so cost is always $0.

For repeatable evals the model can be unloaded (which also clears Ollama's
cache of earlier prompts), and Ollama's list of loaded models says how
much of the model sits on the GPU. Ollama doesn't report how many layers
that is, only bytes.
"""

import os
import time
from typing import Any

import httpx
import ollama

from web_goal_agent.config import OllamaConfig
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

PROVIDER_NAME = "ollama"
DEFAULT_HOST = "http://localhost:11434"
HTTP_NOT_FOUND = 404
# The tag Ollama adds to a model name without one.
DEFAULT_TAG = ":latest"


class OllamaChatModel:
    """ChatModel backed by a model running in a local Ollama server."""

    def __init__(self, config: OllamaConfig, client: ollama.Client | None = None) -> None:
        self._config = config
        self._client = client or ollama.Client(timeout=config.timeout_s)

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
        """Ask Ollama about the model, to check the server is up and the model is pulled."""
        try:
            self._client.show(self.model)
        except ConnectionError as error:
            raise ProviderUnavailableError(
                f"Ollama isn't running at {ollama_host()}. Start it (e.g. `ollama serve`), "
                "or set OLLAMA_HOST if it runs somewhere else."
            ) from error
        except ollama.ResponseError as error:
            if error.status_code == HTTP_NOT_FOUND:
                raise ProviderUnavailableError(
                    f'The model "{self.model}" isn\'t available in Ollama. '
                    f"Download it with `ollama pull {self.model}`."
                ) from error
            raise ProviderUnavailableError(f"Ollama returned an error: {error.error}") from error

    def chat(self, request: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        try:
            response = self._client.chat(
                model=self.model,
                messages=build_messages(request, self._config),
                tools=build_tools(request),
                think=self._config.think,
                options=build_options(self._config),
            )
        except httpx.TimeoutException as error:
            raise ProviderError(
                f"Ollama didn't answer within {self._config.timeout_s:.0f}s. The model may be "
                "too slow on this machine, or the GPU busy with other work. To wait longer, "
                "raise timeout_s in [providers.ollama] in agent.toml."
            ) from error
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as error:
            raise ProviderError(f"Ollama call failed: {error}") from error
        latency_ms = round((time.perf_counter() - started) * 1000)
        return parse_chat_response(response, self.model, latency_ms)

    def unload(self) -> None:
        """Unload the model if Ollama has it loaded (for every client of this server).

        A request with ``keep_alive=0`` and no prompt is how ``ollama stop`` does
        it. Asking only when the model is loaded means this never loads it.
        """
        try:
            if self._loaded_model() is None:
                return
            self._client.generate(model=self.model, keep_alive=0)
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as error:
            raise ProviderError(f"Couldn't unload {self.model} from Ollama: {error}") from error

    def memory_use(self) -> ModelMemory | None:
        """Bytes of the loaded model, and how many are on the GPU, from Ollama's /api/ps."""
        try:
            loaded = self._loaded_model()
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError):
            return None
        if loaded is None or not loaded.size:
            return None
        return ModelMemory(size_bytes=loaded.size, vram_bytes=loaded.size_vram or 0)

    def _loaded_model(self) -> ollama.ProcessResponse.Model | None:
        names = {self.model, self.model + DEFAULT_TAG}
        return next((loaded for loaded in self._client.ps().models if loaded.model in names), None)


def ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST") or DEFAULT_HOST


def build_options(config: OllamaConfig) -> dict[str, Any]:
    """Model options: the context size, plus temperature and seed when they're set."""
    options: dict[str, Any] = {"num_ctx": config.context_tokens}
    if config.temperature is not None:
        options["temperature"] = config.temperature
    if config.seed is not None:
        options["seed"] = config.seed
    return options


def build_messages(request: ChatRequest, config: OllamaConfig) -> list[dict[str, Any]]:
    """System and user messages in Ollama's chat format."""
    user: dict[str, Any] = {"role": "user", "content": request.user_text}
    if request.image_png is not None and config.send_screenshot:
        user["images"] = [ollama.Image(value=request.image_png)]
    return [{"role": "system", "content": request.system}, user]


def build_tools(request: ChatRequest) -> list[dict[str, Any]]:
    """Tool definitions in Ollama's (OpenAI-style) function format."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in request.tools
    ]


def parse_chat_response(
    response: ollama.ChatResponse, requested_model: str, latency_ms: int
) -> ChatResponse:
    """Convert Ollama's reply into a ChatResponse with the first tool call, if any."""
    message = response.message
    tool_call = None
    if message.tool_calls:
        function = message.tool_calls[0].function
        tool_call = ToolCall(name=function.name, arguments=dict(function.arguments))
    text = "\n".join(part for part in (message.thinking, message.content) if part)
    return ChatResponse(
        tool_call=tool_call,
        text=text,
        call=ModelCall(
            provider=PROVIDER_NAME,
            requested_model=requested_model,
            served_model=response.model or requested_model,
            tokens=TokenUsage(
                input_tokens=response.prompt_eval_count or 0,
                output_tokens=response.eval_count or 0,
            ),
            cost_usd=0.0,
            latency_ms=latency_ms,
        ),
    )

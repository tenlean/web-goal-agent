"""The provider-neutral interface every model provider implements (SPEC.md R9.1).

The agent only ever talks to a ``ChatModel``: it sends a ``ChatRequest``
(system prompt, one user message, the tools, maybe a screenshot) and
gets back a ``ChatResponse`` (at most one tool call, any text, and a
``ModelCall`` record of who answered, tokens, cost and latency). Only the
provider modules know about a specific SDK.
"""

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict


class ProviderUnavailableError(Exception):
    """The selected provider can't be used; the message says how to fix it (R9.5)."""


class ProviderError(Exception):
    """A call to the provider failed after the SDK's own retries."""


class ToolSpec(BaseModel):
    """A tool the model may call: a name, what it does, and a JSON Schema for its input."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    input_schema: dict[str, Any]


class ChatRequest(BaseModel):
    """One single-turn request: everything the model needs for one decision."""

    model_config = ConfigDict(frozen=True)

    system: str
    user_text: str
    tools: tuple[ToolSpec, ...]
    image_png: bytes | None = None


class ToolCall(BaseModel):
    """The tool the model chose and the arguments it passed."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any]


class TokenUsage(BaseModel):
    """Token counts for one or more model calls."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_creation_input_tokens=(
                self.cache_creation_input_tokens + other.cache_creation_input_tokens
            ),
        )


class ModelCall(BaseModel):
    """What one model call cost and who answered it (R9.4).

    ``served_model`` can differ from ``requested_model`` when a provider
    falls back to another model (e.g. after a refusal); ``fallback_used``
    makes that explicit so results can be attributed to the right model.
    ``cost_usd`` is None when the model has no price in the config.
    """

    model_config = ConfigDict(frozen=True)

    provider: str
    requested_model: str
    served_model: str
    fallback_used: bool = False
    tokens: TokenUsage = TokenUsage()
    cost_usd: float | None = 0.0
    latency_ms: int = 0


class ChatResponse(BaseModel):
    """The model's reply: at most one tool call, plus any text or reasoning summary."""

    model_config = ConfigDict(frozen=True)

    tool_call: ToolCall | None
    text: str = ""
    refused: bool = False
    call: ModelCall


class ModelMemory(BaseModel):
    """How much memory a loaded local model takes, and how much of it is on the GPU.

    A model that doesn't fit in GPU memory runs partly on the CPU: slower,
    and not guaranteed to give the same results as running fully on the GPU.
    """

    model_config = ConfigDict(frozen=True)

    size_bytes: int
    vram_bytes: int

    @property
    def gpu_share(self) -> float:
        """The fraction of the model on the GPU, 0 to 1."""
        return self.vram_bytes / self.size_bytes if self.size_bytes else 0.0

    @property
    def fully_on_gpu(self) -> bool:
        return self.vram_bytes >= self.size_bytes

    def describe(self) -> str:
        """e.g. ``100% on the GPU (6.2 GB)`` or ``86% on the GPU (5.3 of 6.2 GB)``."""
        size = _gigabytes(self.size_bytes)
        if self.fully_on_gpu:
            return f"100% on the GPU ({size} GB)"
        return f"{self.gpu_share:.0%} on the GPU ({_gigabytes(self.vram_bytes)} of {size} GB)"


def _gigabytes(size_bytes: int) -> str:
    return f"{size_bytes / 1e9:.1f}"


class ChatModel(Protocol):
    """Anything that can answer a ChatRequest. Implemented once per provider."""

    @property
    def provider(self) -> str:
        """Provider name, e.g. "anthropic" or "ollama"."""
        ...

    @property
    def model(self) -> str:
        """The configured model name."""
        ...

    @property
    def accepts_images(self) -> bool:
        """Whether screenshots should be sent with requests (R9.3)."""
        ...

    def check_available(self) -> None:
        """Raise ProviderUnavailableError with a fix-it message if the provider can't be used."""
        ...

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Send one request and return the reply. Raises ProviderError on failure."""
        ...

    def unload(self) -> None:
        """Free a local model from memory, and with it any cached prompt, so the next run
        starts from nothing. Does nothing for a hosted model. Raises ProviderError."""
        ...

    def memory_use(self) -> ModelMemory | None:
        """How much of a local model is on the GPU right now; None for a hosted model,
        a model not loaded, or if it can't be read."""
        ...

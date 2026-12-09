"""Test doubles. Tests never call real model providers (CLAUDE.md, SPEC.md N3)."""

from dataclasses import dataclass, field
from typing import Any

from web_goal_agent.providers.base import (
    ChatRequest,
    ChatResponse,
    ModelCall,
    ModelMemory,
    TokenUsage,
    ToolCall,
)


def tool(name: str, **arguments: Any) -> ToolCall:
    """Shorthand for a scripted tool call, e.g. ``tool("click", element_id=3)``."""
    return ToolCall(name=name, arguments=arguments)


def verdict(passed: bool, reason: str = "Checked against the page.") -> ToolCall:
    """Shorthand for a scripted verification reply."""
    return tool("report_verdict", passed=passed, reason=reason)


@dataclass
class FakeChatModel:
    """A ChatModel that replays scripted replies and remembers every request.

    Each scripted reply is a ToolCall, a string for a text-only reply with
    no tool call, or an exception to raise (e.g. ProviderError). Running out
    of replies fails the test loudly.
    """

    replies: list[ToolCall | str | Exception]
    provider: str = "fake"
    model: str = "fake-model"
    accepts_images: bool = False
    served_model: str | None = None
    tokens_per_call: TokenUsage = field(
        default_factory=lambda: TokenUsage(input_tokens=100, output_tokens=10)
    )
    cost_per_call: float | None = 0.001
    # Reasoning text sent along with every tool call.
    reasoning: str = ""
    requests: list[ChatRequest] = field(default_factory=list)
    # What memory_use() reports, and how many times unload() was called.
    memory: ModelMemory | None = None
    unloads: int = 0

    def check_available(self) -> None:
        pass

    def unload(self) -> None:
        self.unloads += 1

    def memory_use(self) -> ModelMemory | None:
        return self.memory

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("FakeChatModel ran out of scripted replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        served = self.served_model or self.model
        call = ModelCall(
            provider=self.provider,
            requested_model=self.model,
            served_model=served,
            fallback_used=served != self.model,
            tokens=self.tokens_per_call,
            cost_usd=self.cost_per_call,
            latency_ms=5,
        )
        if isinstance(reply, str):
            return ChatResponse(tool_call=None, text=reply, call=call)
        return ChatResponse(tool_call=reply, text=self.reasoning, call=call)

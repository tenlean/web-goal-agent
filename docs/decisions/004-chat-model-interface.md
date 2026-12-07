# 004: One ChatModel interface for Claude and local models

## Context

The agent must run on Claude or a local Ollama model, switchable by
config or flag (SPEC.md R9), and the two must be comparable (R7.5). The
SDKs differ in request shape, tool format, token reporting and errors.

## Decision

A small `ChatModel` protocol in `providers/base.py`:

- `chat(ChatRequest) -> ChatResponse`: system prompt, one user message,
  tools and an optional screenshot in; at most one tool call, any text,
  and a `ModelCall` record out;
- `check_available()`: run before a browser opens, raising
  `ProviderUnavailableError` with a fix-it message (R9.5).

`ModelCall` records the provider, the **requested** model, the model that
**actually served** the call, whether a fallback was used, tokens,
latency and cost (R9.4). Only `anthropic_provider.py` imports `anthropic`
and only `ollama_provider.py` imports `ollama`; a test enforces this.
Verification uses the same interface with a single `report_verdict` tool,
so both providers return a structured verdict.

On Anthropic, the server-side refusal fallback is on by default
(`fallbacks: "default"`): a request declined by a safety classifier is
re-run on Anthropic's default fallback model. The reply then comes from
a different model, so `served_model` and `fallback_used` are recorded on
every call, and cost is computed per attempt at each model's own price
from `usage.iterations`. That way a model comparison knows which model
actually did the work.

Prices live in `agent.toml`. A model with no price gets an unknown
(`None`) cost rather than a guessed one.

## Alternatives considered

- **LiteLLM or LangChain.** These already abstract providers, but they
  hide exactly the details this project needs to show and explain
  (tool-choice limits, fallbacks, token accounting), and they add a
  large dependency.
- **Ollama's OpenAI-compatible endpoint.** It would bring in a third SDK
  and still need Ollama-specific handling for errors and model pulls.
- **A growing message history in the interface.** Not needed, because
  each step is a single-turn request (decision 005).

## Consequences

- Adding a provider means one module and one branch in the factory.
- The interface supports only what the agent needs (single-turn tool
  calls). Streaming and multi-turn conversations would need extending it.
- Cost is only as accurate as the prices in `agent.toml`, which must be
  kept up to date by hand.

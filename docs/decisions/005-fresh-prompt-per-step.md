# 005: Send a fresh single-turn prompt each step

## Context

The model needs the goal, the current page, recent steps and its notes
(SPEC.md R3.2). The usual chat approach appends every step to one
growing conversation.

## Decision

Each step builds one new user message containing:

- the goal;
- the notes saved with `extract`;
- the last `history_steps` steps (default 5), each as
  `action -> result`;
- the current page, wrapped in `<page_content>` tags.

The system prompt and the tool list are identical at every step.

## Alternatives considered

- **A growing conversation** (assistant tool calls and tool results
  appended each step). This is the most natural fit for the API. But
  every old page snapshot stays in the context, so the cost of each step
  grows with the run's length, and old snapshots, whose element IDs are
  no longer valid, can confuse the model. On newer Claude models,
  replayed thinking blocks also come with rules about editing history.
- **A growing conversation with old snapshots trimmed.** This fixes the
  growth, but it means editing history, which breaks prompt caching and
  the thinking-block rules above.

## Consequences

- Request size is roughly constant: about 1,100 tokens per step on the
  test shop.
- The stable prefix (tools and system prompt) can be cached. It may be
  too short to meet Claude's minimum cacheable size;
  `cache_read_input_tokens` will show this when Claude is run.
- The model forgets anything older than the history window unless it
  saved a note. In testing, a small model sometimes skipped notes and
  revisited pages.
- Small local models need little context, so Ollama's context could be
  set to 8,192 tokens, which keeps qwen3:8b entirely on an 8 GB GPU.

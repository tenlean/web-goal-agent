# 003: Expose each action as its own tool

## Context

At every step the model must choose exactly one of nine actions
(SPEC.md R2.1) with the right arguments. Both providers support tool
calling, which returns structured arguments instead of free text the
agent would have to parse.

## Decision

Each action (`navigate`, `click`, `type`, `select`, `scroll`, `back`,
`extract`, `finish`, `give_up`) is a Pydantic model and a separate tool.
The tool's JSON Schema is generated from the model, with every field
required and no extra fields allowed, so it works as a `strict` schema
on the Anthropic API. A tool call is turned back into an action with
the same models, so bad arguments get a precise error.

To keep it to one action per step:

- Anthropic: `tool_choice: auto` with `disable_parallel_tool_use`, plus a
  system-prompt rule. Claude Opus 5.5 rejects forced tool choice
  (`any`/`tool`), so a call can't be forced.
- Ollama: there's no tool_choice. If several calls come back, the first
  is used.
- A reply with no tool call is recorded as a `no_action` error and shown
  to the model at the next step.

## Alternatives considered

- **One `act` tool with an `action` union parameter.** That's one schema
  instead of nine, but nested unions are harder for small local models
  to fill in correctly, and the tool name no longer tells you the action.
- **Ask for JSON in plain text and parse it.** It works with any model,
  but loses schema validation by the API and needs fragile parsing.
- **Structured outputs (`output_config.format`) instead of tools.** It's
  Anthropic-only, so Ollama would need a different path.

## Consequences

- Nine tool definitions add a few hundred tokens to every request. They
  never change, so they can be cached with the system prompt.
- Because tool choice can't be forced, "no tool call" is a normal
  case the loop must handle, and it is: as a recorded error.
- New actions are added in one place (`actions/models.py`) and appear
  as tools automatically.

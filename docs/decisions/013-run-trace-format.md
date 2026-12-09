# 013: One run.json per run, rewritten after every step

## Context

SPEC.md R6.1: each run writes a folder with `run.json` (goal, config,
outcome, totals) and one record per step: what the model saw, its
reasoning, the action, the result, the screenshot, tokens and timing.
The trace has to answer "why did the run end like this?" after the fact,
including for runs that crashed, which are the ones most worth
debugging.

## Decision

- **One JSON file, built from the agent's own models.** `run.json` is a
  `RunTrace` Pydantic model (`agent/trace.py`). Its steps are the same
  `Step`, `ActionResult`, `ModelCall` and `Verification` models the loop
  uses, so nothing is translated by hand, and reading a trace back
  validates it like live data.
- **Each step keeps its snapshot**, the page text the model chose from.
  It is up to `max_chars` (6,000) per step. Without it, a trace shows
  what the agent did but not why.
- **Written as the run goes.** `run.json` is written when the run starts
  (`status: running`) and rewritten after every step. Each write goes to
  `run.json.tmp` and is renamed over `run.json`, so a reader (or a crash)
  never sees half a file. When the run ends, `status` becomes `finished`
  with the outcome, or `errored` with the exception if the run crashed;
  the error is still raised. The step the run crashed in is saved too,
  with its page, screenshot and, if the model had answered, its reply,
  and a `crashed` result.
- **Settings and model.** The effective config is saved, with command-line
  overrides applied, together with the provider and model that ran. It
  holds no secrets: those only come from environment variables.
- **Portable paths.** Screenshot paths are stored relative to the run
  folder, so a folder can be moved or shared.
- **Versioned.** A `trace_version` field is checked before anything else,
  so a trace from an incompatible version gets a clear error instead of a
  confusing validation failure.
- **Eval verdict.** In eval, the runner adds an `eval` section with the
  task, each check's result and the final outcome. The agent may record
  `success` when the eval's checks say `false_success`; the trace keeps
  both.

## Alternatives considered

- **Append-only `steps.jsonl` plus a small `run.json`.** Appending a line
  per step is cheaper than rewriting the file, and it is the usual choice
  for long logs. Here runs are at most a few dozen steps, so rewriting
  costs nothing noticeable, and one file with one schema is simpler to
  read, validate and replay.
- **Writing the trace only at the end.** Simpler, but a crash, a timeout
  or Ctrl+C would lose the whole run.
- **One JSON file per step.** It is easy to write, but every reader must
  gather and order the files, and the run-level fields still need a home.
- **Saving the full prompt sent each step.** It is the most faithful
  record, but it repeats the system prompt and tool schemas every step.
  The prompt is rebuilt from the goal, the snapshot, the recent steps and
  the notes, all of which are in the trace.
- **SQLite.** Good for querying many runs, but it needs a tool to read,
  and a single run is a natural document.

## Consequences

- A run folder is self-describing: `run.json` plus `step-NNN.png`, enough
  for the replay viewer (014) with nothing else.
- A trace is about 5 KB per step on the test sites. Screenshots are by
  far the largest part of a run folder.
- A process killed outright (SIGKILL, power loss) leaves `status:
  running`. The viewer says the run was stopped before it finished.
- Errored eval tasks keep their partial trace, but get no `eval`
  section, since they have no checks or final outcome.

# 006: Eval tasks in YAML with typed, programmatic success checks

## Context

The eval suite needs tasks that anyone can read and add to, each with a
check that decides success without a human or a model judging it
(SPEC.md R7.1). SPEC.md R4 also says that in eval, `success` requires the
task's check to pass, not just the agent's claim.

## Decision

Tasks live in one YAML file per site under `evals/tasks/`. Each task has
a `name`, `goal`, `start` path (relative to the local sites), an optional
`max_steps`, a list of `success` checks that must all pass, and an
optional `reference_answer`. Tests use the reference answer to prove
the checks accept a right answer and reject a wrong one.

There are four check types, each a one-key mapping validated by a
Pydantic model:

| Check | Passes when |
| :- | :- |
| `answer_contains` | the final answer contains the text (case and whitespace ignored) |
| `answer_matches` | the final answer matches a regex (case ignored) |
| `page_contains` | a page contains every listed text; `visit` opens that page first in the same browser, so it sees state such as a cart |
| `final_url_matches` | the URL the agent finished on matches a regex |

The final URL and page text are captured before any `visit`, so every
check judges the same end state.

The final outcome follows R4:

- the agent finished, verification passed, and every check passed:
  `success`;
- the agent claimed success but a check failed: `false_success`, with
  the failed check as the reason;
- anything else: the agent's own outcome.

## Alternatives considered

- **Python functions as checks.** These are the most flexible, but the
  task files would no longer be plain data, and reading a task would mean
  reading code.
- **A model as judge.** This works for open-ended goals, but it's
  non-deterministic, costs money, and shares the agent's blind spots: in
  M2 a verifier passed an unsupported "cheapest" claim.
- **TOML or JSON.** SPEC.md asks for YAML, and JSON has no comments.
- **A Pydantic union over all check types.** A typo in a check type would
  then produce one validation error per type. Looking the type up by its
  single key gives one clear message instead.

## Consequences

- Text checks are deliberately simple. A correct answer phrased
  unexpectedly ("twelve fifty") can fail, so checks are written to accept
  reasonable phrasings (for example `\b(7|seven)\b`).
- There's no negative check type. "Must not mention X" is written as an
  `answer_matches` with a negative lookahead.
- The allowlist and time/cost budgets from R7.1 will be added to this
  format together with their enforcement (M5 and M4).

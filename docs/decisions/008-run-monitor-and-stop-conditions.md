# 008: A run monitor for stop conditions, with page fingerprints

## Context

SPEC.md R4 says every run ends with exactly one of ten outcomes. Three
come from the agent's own choices (`success`, `gave_up`, `false_success`).
The others need the run to be watched: budgets (`step_budget`,
`time_budget`, `cost_budget`), signs it's going nowhere (`stuck_loop`,
`navigation_error`), the page itself (`blocked`), and the rules
(`policy_violation`).

## Decision

- **A `RunMonitor` (`agent/monitor.py`).** It keeps the counters and is
  asked at fixed points:
  - `before_step`: step and time budgets;
  - `after_step`: cost budget, then navigation failures, then stuck loop.

  Each check is a small method of the counters, so it's tested without a
  browser or model. The agent's own decision in a step takes precedence
  over the monitor's.
- **`blocked`** is checked in the loop right after each observation and
  *before* the model is asked, so the agent never acts on a wall (see 009).
- **`policy_violation`** is checked when an action is validated, so a
  forbidden navigation is refused before the browser moves.
- **`stuck_loop`.** Each step records a page fingerprint: a short SHA-256
  of the URL plus the *full* snapshot, not the truncated text. The monitor
  counts every (fingerprint, action) pair over the whole run, and the run
  ends when one reaches `stuck_repeats` (3). Counting over the run rather
  than in a row catches cycles such as A, B, A, B, A.
- **`cost_budget`** is dollars *or* tokens. Free local models and models
  missing from `[pricing]` can't hit a dollar limit, so a token limit
  bounds them too.
- **`navigation_error`** is consecutive load failures or timeouts; any
  other result resets the count. The start page is retried up to the same
  limit, and if it never loads the run ends as `navigation_error` with no
  steps instead of raising.
- **Time** comes from an injected clock, so the time budget can be tested
  without waiting.
- **Provider failures** (API down, Ollama crashed) are not outcomes: the
  run didn't finish, so it says nothing about the agent. They stay
  exceptions, and in eval they're recorded as errored runs, kept out of
  the success rate and counted beside it.

## Alternatives considered

- **Checks written inline in the loop.** Ten stop paths in one method
  would be hard to read and could only be tested end to end.
- **Detecting stuck loops by the same action in a row.** That misses
  cycles between two pages, and it catches legitimate repeats on a page
  that is changing (e.g. "Next page" on a paginated list).
- **Fingerprints from the screenshot.** Screenshots change with things
  that don't matter, such as animations and the caret, and comparing them
  is slower. The snapshot is what the model acts on.
- **Interrupting a model call when the time budget runs out.** The sync
  SDKs can't be cancelled cleanly. Budgets are checked between steps, and
  provider timeouts bound a single call.
- **An `error` outcome for provider failures.** It would mix "the
  infrastructure broke" into the agent's results.

## Consequences

- A run can overshoot a budget by the step in progress.
- Scrolling doesn't change the snapshot, which already covers the whole
  page, so scrolling the same way three times on an unchanged page counts
  as stuck. That's intended: it gains the model nothing.
- The thresholds (`stuck_repeats`, `max_navigation_failures`, the budgets)
  are settings in `agent.toml`, and tasks can override the budgets.

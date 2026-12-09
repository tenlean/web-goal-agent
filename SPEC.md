# web-goal-agent — Specification

A browser agent that takes a goal in plain English and works through web pages, one step at a time, until the goal is done — and when it can't finish, stops cleanly with a clear, specific reason.

The point of the project is **reliable failure as much as success**: every run ends with a typed outcome, every step is recorded and replayable, and the test suite includes tasks designed to make the agent fail.

## 1. Scope

**In scope:** a step-by-step agent loop driving a real browser, a fixed action set, failure detection with typed stop reasons, safety limits, full run traces with an HTML replay viewer, and an evaluation suite on local test websites.

**Out of scope:** solving CAPTCHAs or bypassing logins, paywalls or bot protection; purchases or payments; running many browsers in parallel; a hosted service.

## 2. Stack

| Concern | Choice | Notes |
| :- | :- | :- |
| Language | Python 3.12+ | Managed with `uv` |
| Browser | Playwright (Chromium) | Headless by default, `--headed` to watch |
| Model | Claude via the Anthropic Python SDK, or a local model served by Ollama, both using tool calling for actions | Behind a `ChatModel` interface (R9); provider and model name in config, never hard-coded |
| CLI | Typer | |
| Data models | Pydantic v2 | Observations, actions, steps and outcomes are typed models |
| Test sites | Static HTML/JS served locally during tests and eval | No network needed for the eval suite |
| Tests / lint | pytest, ruff, mypy (strict on `src/`) | |

## 3. Functional requirements

### R1 Observation
- R1.1 Each step captures the URL, page title, and a compact text snapshot of the page built from the accessibility tree: visible interactive elements get short numeric IDs (e.g. `[12] button "Add to cart"`).
- R1.2 The snapshot has a size budget; long pages are truncated with a note saying so.
- R1.3 A screenshot is saved every step (for the trace, and optionally sent to the model).

### R2 Actions
- R2.1 The model chooses exactly one action per step from: `navigate(url)`, `click(id)`, `type(id, text, submit?)`, `select(id, option)`, `scroll(direction)`, `back()`, `extract(note)`, `finish(answer)`, `give_up(reason)`.
- R2.2 Actions are validated before they run: the element ID must exist in the current snapshot and the URL must pass the allowlist (R5).
- R2.3 Each action result is recorded: success, or a typed error such as `element_not_found` or `timeout`, and that result is part of the next observation.

### R3 Agent loop
- R3.1 Loop: observe → decide → validate → act → record, until a stop condition.
- R3.2 The model sees the goal, the current observation, the last few steps and their results, and its own short notes from `extract`.
- R3.3 Before accepting `finish`, the agent runs a verification step: a separate call to the configured model checks the answer against the goal and the final page. If it fails, the run continues or ends as `false_success`.

### R4 Stop reasons and failure detection
Every run ends with exactly one outcome:

| Outcome | Trigger |
| :- | :- |
| `success` | `finish` passed verification (and, in eval, the task's success check passed) |
| `gave_up` | The model called `give_up` with a reason |
| `stuck_loop` | The same page state and action repeated N times (configurable) |
| `step_budget` | Maximum steps reached |
| `time_budget` / `cost_budget` | Time or token cost limit reached |
| `blocked` | A CAPTCHA, login wall or paywall was detected. The agent stops; it never tries to get past it |
| `policy_violation` | The model tried a forbidden action (R5) |
| `navigation_error` | Repeated page load failures or timeouts |
| `false_success` | The agent claimed success but verification or the eval check failed |

### R5 Safety
- R5.1 A domain allowlist in config; navigation anywhere else is refused.
- R5.2 Never enter payment details, passwords or personal data; never confirm purchases or submit forms marked as sensitive. Attempts end the run as `policy_violation`.
- R5.3 Text on web pages is treated as data, never as instructions. A test page with a prompt-injection attempt is part of the eval suite.

### R6 Trace and replay
- R6.1 Each run writes a folder with `run.json` (goal, config, outcome, totals) and one record per step: observation, model reasoning summary, action, result, screenshot path, tokens and timing.
- R6.2 `replay <run>` builds a self-contained HTML viewer to step through a run, screenshot by screenshot, with the failure step highlighted.

### R7 Evaluation suite
- R7.1 Tasks are defined in YAML: goal, start URL, allowlist, budgets, and a programmatic success check (e.g. "the cart page shows item X", "the answer contains 42").
- R7.2 At least 15 tasks on the local test sites: a shop, a docs site, a multi-step form, a search with pagination.
- R7.3 At least 6 tasks are designed to fail, each targeting one outcome: impossible goal, CAPTCHA wall, login wall, infinite pagination, misleading button that leads in circles, prompt-injection page.
- R7.4 `eval` runs the suite and reports success rate, steps, time and cost per task, and how often each outcome occurred, and whether each designed-to-fail task failed **the way it was supposed to**.
- R7.5 `eval --compare <config-a> <config-b>` runs the suite under two configurations (for example two local models served by Ollama) and reports success rates and the outcome breakdown side by side.

### R8 CLI
- `run "<goal>" --start <url>` · `eval [--task <name>]` · `replay <run-dir>` · `--headed` to watch the browser.
- `run` and `eval` accept `--provider` and `--model` to override the config.

### R9 Model providers
- R9.1 All model calls go through one `ChatModel` interface with two implementations: `anthropic` (Claude) and `ollama` (a local model). Nothing outside the provider modules imports a provider SDK.
- R9.2 Switching provider or model is a config change or CLI flag, never a code change.
- R9.3 Sending screenshots to the model is optional per provider, since many local models can't read images; the text snapshot (R1.1) is always enough to act on.
- R9.4 Every step records the provider, model, tokens, latency and cost (zero for local models).
- R9.5 A clear error explains what to do when the selected provider isn't available (no API key set, or Ollama not running or the model not pulled).
- R9.6 Claude is a supported provider, covered by tests with a fake client, but it isn't benchmarked: live runs and comparisons use local models only, so no result depends on an Anthropic API key.

## 4. Non-functional requirements
- N1 One-command setup: `uv sync` and `uv run playwright install chromium`, then a documented quick start that works on a fresh clone.
- N2 All configuration in one file (`agent.toml`), overridable by CLI flags. Secrets only from the environment; `.env.example` lists them.
- N3 Tests cover snapshot building, action validation, every stop condition and the trace format, using a fake model client. Tests never call paid APIs.
- N4 `ruff check`, `ruff format --check`, `mypy` and `pytest` pass on every commit to `main`. CI runs them on every pull request.
- N5 The eval suite is deterministic apart from model behaviour: no live websites.

## 5. Milestones

Each milestone is one branch and one pull request, merged only when its acceptance checks pass.

| # | Milestone | Done when |
| :- | :- | :- |
| M1 | Project skeleton, browser wrapper, page observation | `snapshot <url>` prints a numbered element list; CI green |
| M2 | Action set, model providers (local and Claude), and the agent loop | `run` completes a simple goal on a local test page, with either provider |
| M3 | Local test sites and eval runner with success checks | `eval` runs the success tasks and reports a success rate |
| M4 | Failure detection and typed stop reasons | Each outcome in R4 has a test that triggers it |
| M5 | Safety: allowlist, forbidden actions, injection handling | Policy tests pass; injection page doesn't redirect the agent |
| M6 | Trace recording and HTML replay viewer | `replay` builds a viewer for any run |
| M7 | Designed-to-fail tasks, metrics report, model comparison, README write-up | `eval --compare` shows the outcome breakdown for two local model configurations side by side; README links an example replay of each failure |

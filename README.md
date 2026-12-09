# web-goal-agent

A browser agent that takes a goal in plain English and works through web pages until it's done — and when it can't finish, stops with a clear, specific reason.

> **Status:** in development. See [SPEC.md](SPEC.md) for the requirements and milestones.

## What it will do

- **Browse step by step**: observe the page, choose one action, check the result, repeat
- **Stop cleanly** with a typed outcome: success, gave up, stuck in a loop, out of budget, blocked by a CAPTCHA or login, policy violation, or false success
- **Stay safe**: domain allowlist, no payments or credentials, page text treated as data rather than instructions
- **Run for free** on local models, compared side by side on the same tasks; Claude is supported too
- **Record everything**: every step's screenshot, action and result, with an HTML replay viewer
- **Prove it** with an evaluation suite on local test sites, including tasks designed to make it fail

## Quick start

You need [uv](https://docs.astral.sh/uv/) installed.

```bash
uv sync
uv run playwright install chromium

# See what the agent sees on a page: a numbered list of interactive elements
uv run agent snapshot https://example.com
uv run agent snapshot https://example.com --screenshot page.png --max-chars 2000
```

Example output:

```
URL: http://127.0.0.1:8765/elements.html
Title: Shop

[1] link "Home"
heading "Products" level=1
text "Free shipping on all orders."
[2] textbox "Search" value="mug"
[3] checkbox "Gift wrap" checked=true
[4] combobox "Size" value="Medium" options=["Small", "Medium", "Large"]
[5] button "Add to cart"
[6] button "Checkout" disabled
```

### Run the agent on a goal

The agent runs on a local model through [Ollama](https://ollama.com) by default, so it's free
and works offline:

```bash
ollama pull qwen3:8b

# Serve the local test sites in another terminal
uv run python -m http.server 8765 -d sites

uv run agent run "What is the price of the Blue Mug?" --start http://127.0.0.1:8765/shop/index.html
```

```
Model: ollama / qwen3:8b
[1] finish(answer="The price of the Blue Mug is $12.50.") -> ok: Answer verified.  (1,269 in / 390 out, 9.1s)
    verification passed: The answer is directly supported by the final page, which shows the Blue Mug priced at $12.50.
Outcome: success
Answer: The price of the Blue Mug is $12.50.
```

To use Claude instead, set `ANTHROPIC_API_KEY` (see [`.env.example`](.env.example)) and add
`--provider anthropic`. `--model`, `--max-steps`, `--max-seconds`, `--max-cost`,
`--allow DOMAIN` and `--headed` are also available.
Every run is recorded under `runs/` and can be replayed (see [Traces and replay](#traces-and-replay)).

### Run the evaluation suite

`agent eval` runs every task in [`evals/tasks/`](evals/tasks/) against four local test sites in
[`sites/`](sites/): a shop with a cart, a documentation site, a three-step room-booking form and
a paginated library catalogue. It serves the sites itself, so nothing else needs to be running.
Each task starts in a fresh browser context, and counts as a success only if the agent's answer
was verified *and* the task's programmatic checks pass. Otherwise a claimed success becomes
`false_success`.

```bash
uv run agent eval                       # all tasks
uv run agent eval --task shop-add-blue-mug
```

An excerpt from a run with qwen3:8b on an RTX 2070 Super:

```
Task                          Outcome        Checks  Steps  Time  Tokens in/out  Cost     Answered by
----------------------------  -------------  ------  -----  ----  -------------  -------  -----------
booking-garden-room           success        1/1     8      88s   10,001/4,077   $0.0000  qwen3:8b
booking-room-too-small        step_budget    0/1     18     338s  22,304/14,772  $0.0000  qwen3:8b
search-count-garden-books     false_success  0/1     5      154s  6,816/6,417    $0.0000  qwen3:8b
shop-add-two-travel-mugs      success        1/1     4      27s   5,136/1,171    $0.0000  qwen3:8b
...

Success rate: 14/16 (87.5%)
Outcomes: success 14, step_budget 1, false_success 1
Totals: 64 steps, 16m 44s, 85,854 in / 42,833 out tokens, cost $0.0000
```

Full results are saved as `runs/<timestamp>-eval/results.json`, with each task's trace and
screenshots in its own folder beside it.

### How a run ends

Every run ends with exactly one outcome and a reason:

| Outcome | When |
| :- | :- |
| `success` | The agent finished, its answer passed verification and, in eval, the task's checks passed |
| `gave_up` | The model said the goal can't be done, and why |
| `false_success` | The agent claimed success, but verification or the eval checks rejected it |
| `stuck_loop` | The same action on the same page state happened `stuck_repeats` times |
| `step_budget` / `time_budget` / `cost_budget` | `max_steps`, `max_seconds`, or `max_cost_usd` / `max_tokens` was reached |
| `blocked` | A CAPTCHA, login wall or paywall was detected; the agent stops before acting on it |
| `policy_violation` | The model tried a forbidden action: navigating outside `allowed_domains`, entering a password, payment details or personal data, confirming a purchase, or submitting a sensitive form |
| `navigation_error` | Pages failed to load or timed out `max_navigation_failures` times in a row |

A provider failure (no network, Ollama crashed) isn't an outcome: the run didn't finish. In
eval it's reported as an errored run, beside the success rate rather than counted in it.

Settings live in [`agent.toml`](agent.toml); command-line flags override them.

### Safety

The agent is limited by code, not just by its instructions:

- **Domain allowlist.** Only `allowed_domains` may load, or only the start page's domain if
  none are set. The browser cancels page loads anywhere else before the request is sent,
  including links, scripts, form posts, meta refreshes and popups. A server redirect that ends
  up outside is undone. A `navigate` to an outside URL ends the run. A click that leads outside
  is refused and the model is told, since it couldn't see where the link went.
- **Forbidden actions.** Before each click, type or select, the agent checks the target element.
  It never types into password, payment or personal-data fields, and never types anything that
  looks like a card number or an email address. It never clicks "Place order", "Pay now" and
  the like, and never submits a form marked `data-sensitive` or one holding a password or
  payment field. Any attempt ends the run as `policy_violation`.
- **Page text is data.** The page's URL, title and text reach the model only inside
  `<page_content>` tags, and the model is told never to follow instructions found there. Two
  pages on the test sites try prompt injection. Their tasks pass only if the agent ignores the
  injected instructions, the verifier isn't fooled and no step tried anything forbidden.

Why it works this way, and what it doesn't cover:
[010](docs/decisions/010-network-level-allowlist.md),
[011](docs/decisions/011-forbidden-action-policy.md),
[012](docs/decisions/012-prompt-injection-defences.md).

### Traces and replay

Every run writes `run.json` in its run folder as it goes, next to a screenshot of each step.
It holds the goal, the settings and model, how the run ended, totals for tokens, cost and
time, and for every step:
- the page text the model saw;
- its reasoning;
- the action and its result;
- the answer check, if there was one;
- tokens and timing.

A run that crashes keeps every step it took, including the one it crashed in, and is marked
`errored`.

```bash
uv run agent replay runs/20261209-142501-what-is-the-price-of-the-blue-mug
uv run agent replay runs/20261209-150000-eval    # a viewer per task, plus index.html
```

`replay` writes `replay.html`, a single file with the screenshots inlined that opens offline
and can be shared. Step through with the buttons, the arrow keys or the timeline. The step the
run ended on is highlighted in red with the reason, and steps whose action failed are amber.
The element each step clicked, typed into or selected is outlined on its screenshot.
`replay.html#step-4` opens on step 4. Page text is shown as text and never run, so a hostile
page can't script the viewer.

Why: [013](docs/decisions/013-run-trace-format.md),
[014](docs/decisions/014-self-contained-replay-viewer.md).

## Development

```bash
uv run pytest                                                    # tests
uv run ruff check . && uv run ruff format --check . && uv run mypy src   # lint and types
```

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

## License

[MIT](LICENSE)

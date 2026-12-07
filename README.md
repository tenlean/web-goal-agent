# web-goal-agent

A browser agent that takes a goal in plain English and works through web pages until it's done — and when it can't finish, stops with a clear, specific reason.

> **Status:** in development. See [SPEC.md](SPEC.md) for the requirements and milestones.

## What it will do

- **Browse step by step**: observe the page, choose one action, check the result, repeat
- **Stop cleanly** with a typed outcome: success, gave up, stuck in a loop, out of budget, blocked by a CAPTCHA or login, policy violation, or false success
- **Stay safe**: domain allowlist, no payments or credentials, page text treated as data rather than instructions
- **Run for free** on a local model, or with Claude, and compare the two on the same tasks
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

Settings live in [`agent.toml`](agent.toml); command-line flags override them.

## Development

```bash
uv run pytest                                                    # tests
uv run ruff check . && uv run ruff format --check . && uv run mypy src   # lint and types
```

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

## License

[MIT](LICENSE)

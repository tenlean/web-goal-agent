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

### Run the agent on a goal

The agent runs on a local model through [Ollama](https://ollama.com) by default, so it's free
and works offline:

```bash
ollama pull qwen3:8b

# Serve the small test shop in another terminal
uv run python -m http.server 8765 -d tests/pages

uv run agent run "What is the price of the Blue Mug?" --start http://127.0.0.1:8765/shop/index.html
```

```
Model: ollama / qwen3:8b
[1] click(element_id=4) -> ok: Clicked [4]  (1,060 in / 195 out, 3.4s)
[2] extract(note="The Blue Mug costs $12.50.") -> ok: Saved the note.  (1,052 in / 145 out, 2.5s)
[3] finish(answer="The Blue Mug costs $12.50.") -> ok: Answer verified.  (1,085 in / 161 out, 2.8s)
    verification passed: The answer correctly states the Blue Mug's price as $12.50, which is explicitly mentioned on the final product page.
Outcome: success
Answer: The Blue Mug costs $12.50.
```

To use Claude instead, set `ANTHROPIC_API_KEY` (see [`.env.example`](.env.example)) and add
`--provider anthropic`. `--model`, `--max-steps` and `--headed` are also available.
Screenshots of every step are saved under `runs/`.

Settings live in [`agent.toml`](agent.toml); command-line flags override them.

## Development

```bash
uv run pytest                                                    # tests
uv run ruff check . && uv run ruff format --check . && uv run mypy src   # lint and types
```

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

## License

[MIT](LICENSE)

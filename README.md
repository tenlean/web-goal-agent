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

## License

[MIT](LICENSE)

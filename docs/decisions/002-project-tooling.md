# 002: Project tooling and layout

## Context

The project needs reproducible setup (SPEC.md N1), strict checks on
every commit (N4), and code that's easy to explain.

## Decision

- **uv** for Python versions, virtualenv and a committed lock file. One
  command (`uv sync`) reproduces the environment.
- **`src/` layout** with one package, `web_goal_agent`. Tests run
  against the installed package, not loose files.
- **Python 3.12 pinned** in `.python-version`. It's the minimum SPEC.md
  allows, so CI proves that version works.
- **ruff** for linting and formatting, **mypy --strict** on `src/`, and
  **pytest**. All run in GitHub Actions on every push to a milestone
  branch and every pull request.
- **Playwright's sync API.** The agent does one thing at a time, so
  async code would add complexity with no benefit.
- **Tests use a local HTTP server** that serves `tests/pages/`, never
  live websites (N5).

## Alternatives considered

- **pip + venv, or Poetry.** uv is much faster, installs Python itself,
  and is what SPEC.md specifies.
- **black + flake8 + isort.** ruff replaces all three with one tool.
- **Playwright's async API.** It would only pay off for parallel
  browsing, which is out of scope.

## Consequences

- Playwright's sync API allows only one running instance per thread.
  Tests share a single browser, and tests that launch the CLI run it in
  a subprocess.

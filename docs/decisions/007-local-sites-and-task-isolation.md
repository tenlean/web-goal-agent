# 007: Static local test sites, one browser, a fresh context per task

## Context

Eval results must not depend on the internet or on websites changing
(SPEC.md N5), and one task must not affect the next. For example, a
Blue Mug left in the cart by one task must not be there for the next.

## Decision

- **Static sites in `sites/`.** There are four: a shop, docs, a
  room-booking form and a paginated catalogue. They're plain HTML and
  JavaScript, with no randomness and no dates that depend on today.
  State such as a cart or a booking lives in `localStorage`.
- **A built-in server.** `eval` serves `sites/` on a free port on
  127.0.0.1 for the length of the run, so there's nothing extra to start.
- **One Chromium, a fresh context per task.** A browser context is like
  a fresh browser profile: its own cookies, localStorage and history.
  Each task starts in a new one, so state can't leak between tasks.
- **The multi-step form is a meeting-room booking,** not a sign-up form,
  so no task asks the agent to enter personal data, which R5.2 forbids.

## Alternatives considered

- **A new browser process per task.** It gives the same isolation but
  costs about half a second to launch each time. Playwright's sync API
  also allows only one running instance per thread, so the tests couldn't
  run the eval next to the shared test browser.
- **Snapshots of real websites.** They're realistic, but saved pages
  break, have copyright issues and are hard to make deterministic.
- **A server-side app (e.g. Flask) for state.** It's more realistic, but
  it adds a dependency and server state that would need resetting between
  tasks. localStorage per context resets for free.

## Consequences

- Sites are small and well-behaved compared with the real web. They test
  the agent's reasoning and use of the actions, not its robustness to
  messy pages. M7's designed-to-fail tasks add hostile cases.
- Because state is in localStorage, success checks can inspect it by
  visiting a page in the same context (`page_contains` with `visit`).
- The port changes every run, so URLs in results differ between runs.
  Task names, not URLs, identify tasks.

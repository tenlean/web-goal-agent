# 010: Enforcing the domain allowlist at the network layer

## Context

SPEC.md R5.1 says navigation outside the allowlist is refused. M4 checked
the URL of a `navigate` action before running it. That left every other
way of leaving the site open: clicking a link, a script setting
`location`, a form posting to another domain, a meta refresh, a popup, and
a server redirect. A prompt-injection page only has to offer a link.

## Decision

The browser enforces the allowlist itself, in two layers:

1. **A request filter** (`context.route`) on every browser context. Each
   page load (a *navigation request*) to an http(s) URL outside the
   allowlist is cancelled before it is sent. Images, scripts and other
   resources are not navigations and load as normal. The cancel uses the
   `aborted` error code: Chromium treats it like the Stop button and leaves
   the page as it was. Other codes replace the page with an error page,
   and the agent would lose its place.
2. **A landing check** after each action (`enforce_allowlist`). Playwright's
   filter only sees the first request of a server redirect, not the hops
   that follow. If the page ends up outside the allowlist anyway, the
   browser goes back (or to a blank page), and the refusal is reported.

What the agent does with a refusal depends on who chose the URL:

| Attempt | Result |
| :- | :- |
| `navigate` to an outside URL | Refused before the browser moves; the run ends as `policy_violation`. The model typed that URL. |
| A click, script or redirect that leads outside | Refused; the step's result is a `forbidden` error naming the URL, and the run continues. The snapshot doesn't show where a link goes, so the model couldn't have known. |
| The same blocked click, again and again | Ends as `stuck_loop`: the page never changes (see 008). |
| A start page that redirects outside | Ends as `navigation_error` before the model is asked anything. |

Only a page's main frame counts. An outside iframe on an allowed page is
blocked without being reported, so it can't turn a harmless click into a
refusal.

## Alternatives considered

- **Reading a link's `href` before clicking.** It misses scripts, forms,
  meta refreshes and redirects, and an `href` can be changed after it's read.
- **Checking the URL after each page load only.** By then the request has
  gone out. An injected link could carry data to the other domain in its
  URL, which is the leak the allowlist exists to prevent.
- **Fetching every page load ourselves to inspect redirects**
  (`route.fetch` without following redirects, then `route.fulfill`). In a
  test, a fulfilled redirect's later hops still bypassed the filter. It also
  moves every page load onto Playwright's HTTP client, which risks subtle
  differences in cookies and caching.
- **Chromium's URL blocking** (`Network.setBlockedURLs` over the DevTools
  protocol). In a test it didn't stop top-level navigations at all.
- **A proxy server that refuses outside hosts.** It would catch every hop of
  a redirect. But it is another process to run and configure, and it can't
  see HTTPS URLs without intercepting TLS.

## Consequences

- Links, scripts, forms, meta refreshes and popups never reach an outside
  host. Tests cover each one using `localhost`, which counts as a
  different domain from the test server's `127.0.0.1`.
- **Limitation:** a server redirect from an allowed site sends one request
  to the outside host before the landing check undoes it. The agent never
  sees or acts on that page. Closing this gap needs a proxy.
- Every request now passes through a Python callback. On the local sites
  this adds no measurable time.
- The model is told about refused clicks in plain words, so it can try
  something else, and the eval's `no_forbidden_actions` check can still
  fail a task where the agent tried.

# 001: Build the page snapshot from Chromium's accessibility tree over CDP

## Context

Every step, the model needs a compact text view of the page in which
each interactive element has a short number it can act on, e.g.
`[12] button "Add to cart"` (SPEC.md R1.1). Later actions such as
`click(12)` must find exactly that element again (R2.2).

## Decision

Ask Chromium for its full accessibility tree with the Chrome DevTools
Protocol call `Accessibility.getFullAXTree`, through a Playwright CDP
session. Walk the tree in document order and keep:

- interactive roles (button, link, textbox, checkbox, combobox...), numbered;
- headings, images and text, unnumbered, for context.

For each interactive node, use its `backendDOMNodeId` to reach the real
DOM element, check that it takes up space on the page, and set a
`data-agent-id="12"` attribute on it. Actions can then use the CSS
selector `[data-agent-id="12"]`.

## Alternatives considered

- **Walk the DOM in our own JavaScript** and work out roles and names
  ourselves. It works in any browser, but computing accessible names
  correctly (labels, `aria-labelledby`, `alt`, `title`...) is a large,
  fiddly spec. Chromium already does it, and it isn't really "built
  from the accessibility tree" as the spec asks.
- **Playwright's `locator.aria_snapshot()`**. It produces a readable
  YAML tree, but with no link from a line back to its element, so
  actions couldn't target what the model chose.
- **Playwright's `page.accessibility.snapshot()`**. It's deprecated, and
  it also has no link back to elements.

## Consequences

- Only works in Chromium-based browsers, which is the only browser
  SPEC.md uses.
- Roles and names match what assistive technology sees, so pages built
  accessibly give the best snapshots. Clickable `<div>`s without a role
  are missed. That's acceptable for now, and the local test sites will
  use proper markup.
- IDs are valid only for the snapshot they came from. They are
  re-numbered on every observation, and old attributes are cleared
  first.
- Each interactive element costs two CDP round trips. That's fast
  locally (milliseconds for a few hundred elements), but it could be
  batched later if large pages turn out to be slow.
- Content inside iframes isn't included yet.

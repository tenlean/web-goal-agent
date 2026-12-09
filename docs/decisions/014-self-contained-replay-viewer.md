# 014: A self-contained HTML replay viewer

## Context

SPEC.md R6.2: `replay <run>` builds a self-contained HTML viewer to step
through a run, screenshot by screenshot, with the failure step
highlighted. Viewers will be shared: M7's README links an example replay
of each failure. And the traces hold text from web pages, some of which
is hostile by design (the prompt-injection pages, 012).

## Decision

- **One HTML file per run, everything inlined.** `replay.html` is a fixed
  template (`replay/viewer.html` and `style.css`) filled with the trace
  as JSON, each screenshot as a base64 `data:` URI, and inline CSS and
  script. No server, no network, no external files: it opens straight
  from disk and keeps working when moved, emailed or attached.
- **Data as JSON, drawn by a small script.** Python fills one JSON block.
  About 200 lines of plain JavaScript render the header and the current
  step. Stepping, the timeline, arrow keys and `#step-N` links all happen
  in the page. Display strings such as `click(element_id=2)` are worked
  out in Python, so they match the terminal output exactly.
- **Failure step.** For any outcome but success, the highlighted step is
  the last one taken, since every stop reason is decided at or just after
  the last step. A crashed run is highlighted at the last step it
  finished. Steps whose action failed or was refused are marked too, in a
  different colour.
- **The element acted on is outlined.** Before a click, type or select
  runs, the loop records where its element is in the viewport
  (`target_box`, from Playwright's `bounding_box`). It is measured after
  validation but before the policy check, so a refused action, such as
  typing into a password field, still shows which field it was. The
  viewer draws a ring at that spot on the screenshot. Both are in CSS
  pixels of the same viewport, so no scaling is needed beyond
  percentages. Anything outside the screenshot is cut off, and an
  element entirely outside isn't outlined.
- **Eval folders.** `replay` on an eval folder builds a viewer for every
  task, plus an `index.html` listing each task, its outcome and a link.
- **Built on request.** Viewers are not written automatically after every
  run, because a viewer copies every screenshot. `run` and `eval` print
  the exact `replay` command instead.
- **Untrusted text stays text.** A page can put HTML in its title or
  text. The JSON has every `<` written as `\u003c`, so it can't close its
  `<script>` element. The script only sets `textContent`, never
  `innerHTML`. The index page escapes everything it writes. A test page
  with HTML in its title and text checks that none of it runs.

## Alternatives considered

- **Linking screenshots instead of inlining them.** Files would be about a
  quarter smaller and nothing would be copied, but the viewer would break
  as soon as it was moved away from its folder. SPEC.md asks for
  self-contained.
- **Rendering all the HTML in Python (Jinja2 or f-strings).** It would
  work without JavaScript, but stepping through a run needs a script
  anyway. Generating every step's HTML would also mean escaping by hand
  in many places, rather than once at the JSON boundary.
- **A small local web server or single-page app.** It could browse many
  runs and load screenshots lazily. But it is a process to start, can't
  be attached to an issue, and is more than M6 needs.
- **Turning screenshots into a video or GIF.** Easy to watch, but it
  loses the per-step text (reasoning, result, snapshot), which is the
  point of the trace.

## Consequences

- A viewer is a little larger than its screenshots: base64 adds a third.
  On the test sites it is about 55 KB per step, so a 10-step run is
  about 0.6 MB.
- The viewer needs JavaScript. Without it, only the empty layout shows.
- The outline assumes the screenshot is the viewport at a device scale
  factor of 1, which is how the browser is launched. A page that moves
  between the screenshot and the measurement (an animation, a late
  banner) would put the ring slightly off.
- Changing the trace format (013) can mean changing the script. The
  viewer reads the same field names that `run.json` holds.

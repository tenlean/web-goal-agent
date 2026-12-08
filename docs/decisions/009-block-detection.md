# 009: Detecting CAPTCHAs, login walls and paywalls with conservative heuristics

## Context

SPEC.md R4 requires the agent to stop as `blocked` when it meets a CAPTCHA,
login wall or paywall, and never to try to get past one. A false
positive stops a good run; a false negative lets the model try to get
past a wall.

## Decision

Detection has two halves:

1. **`read_signals`** runs one script in the page. It collects visible
   password fields, visible CAPTCHA widgets (reCAPTCHA, hCaptcha or
   Turnstile elements or iframes), visible paywall elements (id or class
   containing "paywall"), and the title, top headings and text.
2. **`classify_block`** decides from those signals alone, in this order:

| Wall | Evidence |
| :- | :- |
| CAPTCHA | a visible CAPTCHA widget, or text such as "verify you are human" or "I'm not a robot" |
| Login wall | a visible password field on a page whose title or main heading says "Sign in" or "Log in", or text such as "sign in to continue" or "you must be logged in" |
| Paywall | a visible paywall element, or text such as "subscribe to continue reading" or "subscribers only" |

The loop checks after every observation and before the model is asked.
On a match the run ends with the kind and the evidence as its reason, and
the step is recorded without a model call.

The rules ignore what ordinary pages contain, and tests cover each case:

- a "Sign in" link in a header;
- a newsletter "Subscribe" box;
- the invisible reCAPTCHA badge (`size=invisible`) that many sites load;
- hidden login forms;
- a password field on a page that isn't about signing in, such as
  "Change password".

## Alternatives considered

- **Asking the model whether the page is blocked.** It would cost a call
  every step and could be talked out of it by the page (R5.3). It's also
  non-deterministic.
- **Stopping on any password field.** Too many false positives: settings
  pages, sign-up forms, dropdown login forms.
- **Detecting by HTTP status (401/402/403).** Most real walls return 200
  with a page in front, so status codes catch few of them.
- **A screenshot classifier.** Heavier, harder to explain, and needs
  training data.

## Consequences

- These are heuristics. A wall with unusual wording or markup can slip
  through. The model's system prompt also tells it never to enter
  passwords, and R5.2's enforcement in M5 adds a second line of defence.
- The phrase lists are English-only.
- Every page on the eval sites is tested not to trip detection, so the
  rules can't silently break the success tasks.

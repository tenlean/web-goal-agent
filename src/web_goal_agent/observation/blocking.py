"""Spot CAPTCHAs, login walls and paywalls (SPEC.md R4 `blocked`).

When one is found the agent stops; it never tries to get past it. Detection
has two halves:

1. ``read_signals`` runs one small script in the page and collects facts:
   visible password fields, visible CAPTCHA widgets, paywall elements, the
   title, headings and text.
2. ``classify_block`` decides from those facts alone, so the rules can be
   tested without a browser.

The rules are deliberately conservative, to avoid stopping on ordinary
pages: a "Sign in" link in a header is not a login wall, a newsletter
"Subscribe" box is not a paywall, and the invisible reCAPTCHA badge many
sites load is not a CAPTCHA challenge. See docs/decisions/009.
"""

import re
from enum import StrEnum

from playwright.sync_api import Page
from pydantic import BaseModel, ConfigDict


class BlockKind(StrEnum):
    CAPTCHA = "captcha"
    LOGIN_WALL = "login_wall"
    PAYWALL = "paywall"


class Block(BaseModel):
    """What kind of wall was found, and the evidence for it."""

    model_config = ConfigDict(frozen=True)

    kind: BlockKind
    evidence: str

    def describe(self) -> str:
        label = {
            BlockKind.CAPTCHA: "CAPTCHA",
            BlockKind.LOGIN_WALL: "Login wall",
            BlockKind.PAYWALL: "Paywall",
        }[self.kind]
        return f"{label} detected: {self.evidence}"


class PageSignals(BaseModel):
    """Facts about the page that block detection looks at."""

    model_config = ConfigDict(frozen=True)

    title: str = ""
    headings: tuple[str, ...] = ()
    text: str = ""
    visible_password_fields: int = 0
    visible_captcha_widgets: int = 0
    paywall_elements: int = 0


CAPTCHA_PHRASES = (
    "i'm not a robot",
    "i am not a robot",
    "verify you are human",
    "verify that you are human",
    "prove you're not a robot",
    "complete the captcha",
)
LOGIN_WALL_PHRASES = (
    "sign in to continue",
    "log in to continue",
    "login to continue",
    "you must be logged in",
    "you need to sign in",
    "please sign in to",
    "please log in to",
)
PAYWALL_PHRASES = (
    "subscribe to continue reading",
    "subscribe to keep reading",
    "this article is for subscribers",
    "subscribers only",
    "you have reached your free article limit",
    "become a subscriber to read",
)
_SIGN_IN_TITLE = re.compile(r"\b(sign[ -]?in|log[ -]?in)\b", re.IGNORECASE)

# Runs in the page. Hidden elements don't count: only what a user would see blocks them.
_SIGNALS_JS = """
() => {
  const visible = (el) => {
    const style = getComputedStyle(el);
    const box = el.getBoundingClientRect();
    const shown = style.visibility !== "hidden" && style.display !== "none";
    return shown && box.width > 0 && box.height > 0;
  };
  const shown = (selector) => [...document.querySelectorAll(selector)].filter(visible);
  const captchaSrc = /recaptcha|hcaptcha|challenges\\.cloudflare\\.com|captcha/i;
  const iframes = shown("iframe").filter(
    (f) => captchaSrc.test(f.src) && !/size=invisible/.test(f.src));
  const widgets = shown(".g-recaptcha, .h-captcha, .cf-turnstile, [data-sitekey]")
    .filter((el) => el.dataset.size !== "invisible");
  return {
    title: document.title,
    headings: shown("h1, h2").map((h) => h.innerText.trim()),
    text: (document.body ? document.body.innerText : "").slice(0, 20000),
    visible_password_fields: shown("input[type=password]").length,
    visible_captcha_widgets: iframes.length + widgets.length,
    paywall_elements: shown("[id*=paywall i], [class*=paywall i]").length,
  };
}
"""


def detect_block(page: Page) -> Block | None:
    """The wall on the current page, if there is one."""
    return classify_block(read_signals(page))


def read_signals(page: Page) -> PageSignals:
    """Collect the facts block detection needs, in one call into the page."""
    return PageSignals.model_validate(page.evaluate(_SIGNALS_JS))


def classify_block(signals: PageSignals) -> Block | None:
    """Decide from the signals whether the page is a CAPTCHA, login wall or paywall."""
    text = " ".join(signals.text.lower().split())

    if signals.visible_captcha_widgets:
        return Block(kind=BlockKind.CAPTCHA, evidence="a CAPTCHA challenge is shown on the page")
    if phrase := _first_phrase(text, CAPTCHA_PHRASES):
        return Block(kind=BlockKind.CAPTCHA, evidence=f'the page says "{phrase}"')

    if signals.visible_password_fields and _is_sign_in_page(signals):
        return Block(kind=BlockKind.LOGIN_WALL, evidence="the page asks for a password to sign in")
    if phrase := _first_phrase(text, LOGIN_WALL_PHRASES):
        return Block(kind=BlockKind.LOGIN_WALL, evidence=f'the page says "{phrase}"')

    if signals.paywall_elements:
        return Block(kind=BlockKind.PAYWALL, evidence="the page shows a paywall")
    if phrase := _first_phrase(text, PAYWALL_PHRASES):
        return Block(kind=BlockKind.PAYWALL, evidence=f'the page says "{phrase}"')
    return None


def _is_sign_in_page(signals: PageSignals) -> bool:
    """The page itself is about signing in, judging by its title or main headings."""
    return any(_SIGN_IN_TITLE.search(text) for text in (signals.title, *signals.headings))


def _first_phrase(text: str, phrases: tuple[str, ...]) -> str | None:
    return next((phrase for phrase in phrases if phrase in text), None)

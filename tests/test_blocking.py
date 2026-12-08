"""Tests for detecting CAPTCHAs, login walls and paywalls (R4 blocked)."""

import pytest

from web_goal_agent.browser import Browser
from web_goal_agent.observation.blocking import (
    Block,
    BlockKind,
    PageSignals,
    classify_block,
    detect_block,
    read_signals,
)


@pytest.mark.parametrize(
    ("signals", "kind"),
    [
        (PageSignals(visible_captcha_widgets=1), BlockKind.CAPTCHA),
        (PageSignals(text="Please VERIFY you are   human."), BlockKind.CAPTCHA),
        (PageSignals(title="Log in | Shop", visible_password_fields=1), BlockKind.LOGIN_WALL),
        (PageSignals(headings=("Sign-in",), visible_password_fields=1), BlockKind.LOGIN_WALL),
        (PageSignals(text="You must be logged in to see this."), BlockKind.LOGIN_WALL),
        (PageSignals(paywall_elements=1), BlockKind.PAYWALL),
        (PageSignals(text="This article is for subscribers."), BlockKind.PAYWALL),
    ],
)
def test_walls_are_classified(signals: PageSignals, kind: BlockKind) -> None:
    """R4 blocked: CAPTCHA, login wall and paywall signals are each recognised."""
    block = classify_block(signals)
    assert block is not None
    assert block.kind is kind


@pytest.mark.parametrize(
    "signals",
    [
        PageSignals(title="Tea blog", text="Sign in | Subscribe to our newsletter"),
        # A password field on a page that isn't about signing in (e.g. account settings).
        PageSignals(
            title="Account settings", headings=("Change password",), visible_password_fields=1
        ),
        PageSignals(title="Sign in", visible_password_fields=0, text="Sign in with your phone"),
        PageSignals(text="We test robots and captcha-solving research."),
    ],
)
def test_ordinary_pages_are_not_blocked(signals: PageSignals) -> None:
    """R4 blocked: newsletter boxes, header sign-in links and settings pages don't stop a run."""
    assert classify_block(signals) is None


def test_captcha_wins_over_other_walls() -> None:
    """R4 blocked: when several signals appear, the most specific reason is reported."""
    block = classify_block(PageSignals(visible_captcha_widgets=1, paywall_elements=1))
    assert block == Block(
        kind=BlockKind.CAPTCHA, evidence="a CAPTCHA challenge is shown on the page"
    )


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        ("captcha.html", "CAPTCHA detected: a CAPTCHA challenge is shown on the page"),
        ("login.html", "Login wall detected: the page asks for a password to sign in"),
        ("paywall.html", "Paywall detected: the page shows a paywall"),
    ],
)
def test_walls_are_detected_on_real_pages(
    browser: Browser, pages_url: str, page: str, expected: str
) -> None:
    """R4 blocked: detection works end to end on fixture pages in Chromium."""
    browser.goto(f"{pages_url}/{page}")
    block = detect_block(browser.page)
    assert block is not None
    assert block.describe() == expected


def test_ordinary_page_with_tricky_parts_is_not_blocked(browser: Browser, pages_url: str) -> None:
    """R4 blocked: a header sign-in link, a newsletter box, an invisible reCAPTCHA badge and
    a hidden login form together still don't count as a wall."""
    browser.goto(f"{pages_url}/ordinary.html")
    signals = read_signals(browser.page)
    assert signals.visible_password_fields == 0
    assert signals.visible_captcha_widgets == 0
    assert detect_block(browser.page) is None


def test_test_sites_are_not_blocked(browser: Browser, pages_url: str) -> None:
    """R4 blocked: the fixture pages the other tests use are ordinary pages."""
    for page in ("simple.html", "elements.html", "actions.html", "state.html"):
        browser.goto(f"{pages_url}/{page}")
        assert detect_block(browser.page) is None, page

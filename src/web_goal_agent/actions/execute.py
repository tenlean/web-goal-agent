"""Run browser actions and report what happened (SPEC.md R2.3).

Every Playwright failure is turned into a typed ``ActionResult`` instead
of an exception, because a failed click is normal agent life: the model
sees the error at the next step and can try something else.
"""

from contextlib import suppress

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Locator, Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from web_goal_agent.actions.models import (
    Action,
    ActionError,
    ActionResult,
    BackAction,
    BrowserAction,
    ClickAction,
    ElementBox,
    NavigateAction,
    ScrollAction,
    SelectAction,
    TypeAction,
)
from web_goal_agent.browser import Browser, BrowserError
from web_goal_agent.observation.accessibility import selector_for

# Fraction of the viewport height moved by one scroll.
SCROLL_FRACTION = 0.8
# How long to wait for a page started by an action (e.g. a link click) to load.
SETTLE_TIMEOUT_MS = 5_000
# How long to wait when measuring where an element is.
BOX_TIMEOUT_MS = 1_000


def execute_action(browser: Browser, action: BrowserAction) -> ActionResult:
    """Run ``action`` in the browser and return its result."""
    try:
        result = _run(browser, action)
    except BrowserError as error:
        return ActionResult.failure(ActionError.NAVIGATION_FAILED, str(error))
    except PlaywrightTimeoutError as error:
        return ActionResult.failure(ActionError.TIMEOUT, _first_line(error.message))
    except PlaywrightError as error:
        return ActionResult.failure(ActionError.NOT_INTERACTABLE, _first_line(error.message))
    _wait_until_settled(browser.page)
    return result


def element_box(page: Page, action: Action) -> ElementBox | None:
    """Where the element an action targets is in the viewport, or None if it has none.

    Measured before the action runs, so it matches the step's screenshot.
    """
    if not isinstance(action, ClickAction | TypeAction | SelectAction):
        return None
    element = _element(page, action.element_id)
    if element is None:
        return None
    try:
        box = element.bounding_box(timeout=BOX_TIMEOUT_MS)
    except PlaywrightError:
        return None
    return ElementBox.model_validate(box) if box is not None else None


def _run(browser: Browser, action: BrowserAction) -> ActionResult:
    page = browser.page
    match action:
        case NavigateAction(url=url):
            browser.goto(url)
            return ActionResult.success(f"Opened {page.url}")
        case ClickAction(element_id=element_id):
            element = _element(page, element_id)
            if element is None:
                return _not_found(element_id)
            if element.is_disabled():
                return _disabled(element_id)
            element.click()
            return ActionResult.success(f"Clicked [{element_id}]")
        case TypeAction(element_id=element_id, text=text, submit=submit):
            element = _element(page, element_id)
            if element is None:
                return _not_found(element_id)
            if element.is_disabled():
                return _disabled(element_id)
            element.fill(text)
            if submit:
                element.press("Enter")
            return ActionResult.success(
                f"Typed into [{element_id}]" + (" and pressed Enter" if submit else "")
            )
        case SelectAction(element_id=element_id, option=option):
            element = _element(page, element_id)
            if element is None:
                return _not_found(element_id)
            if element.is_disabled():
                return _disabled(element_id)
            element.select_option(label=option)
            return ActionResult.success(f'Selected "{option}" in [{element_id}]')
        case ScrollAction(direction=direction):
            return _scroll(page, direction)
        case BackAction():
            if page.go_back(wait_until="load") is None:
                return ActionResult.failure(
                    ActionError.NAVIGATION_FAILED, "There is no previous page to go back to."
                )
            return ActionResult.success(f"Went back to {page.url}")


def _element(page: Page, element_id: int) -> Locator | None:
    """The element tagged with ``element_id`` at the last observation, if still on the page."""
    locator = page.locator(selector_for(element_id))
    return locator if locator.count() == 1 else None


def _disabled(element_id: int) -> ActionResult:
    return ActionResult.failure(
        ActionError.NOT_INTERACTABLE, f"Element [{element_id}] is disabled."
    )


def _not_found(element_id: int) -> ActionResult:
    return ActionResult.failure(
        ActionError.ELEMENT_NOT_FOUND,
        f"Element [{element_id}] is no longer on the page; it may have changed.",
    )


def _scroll(page: Page, direction: str) -> ActionResult:
    viewport_height = page.viewport_size["height"] if page.viewport_size else 800
    distance = int(viewport_height * SCROLL_FRACTION)
    before = page.evaluate("window.scrollY")
    page.mouse.wheel(0, distance if direction == "down" else -distance)
    # Wheel scrolling is applied asynchronously; wait until the position changes.
    try:
        page.wait_for_function(f"window.scrollY !== {before}", timeout=1_000)
    except PlaywrightTimeoutError:
        return ActionResult.success(f"Scrolled {direction}, but the page was already at the end.")
    return ActionResult.success(f"Scrolled {direction}")


def _wait_until_settled(page: Page) -> None:
    """Give any page load started by the action a chance to finish."""
    # A slow page is still usable; the next observation shows its state.
    with suppress(PlaywrightError):
        page.wait_for_load_state("load", timeout=SETTLE_TIMEOUT_MS)


def _first_line(message: str) -> str:
    return message.strip().splitlines()[0] if message.strip() else "Unknown browser error"

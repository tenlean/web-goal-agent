"""A small wrapper around Playwright's Chromium.

The rest of the agent talks to this class instead of to Playwright
directly, so browser start-up, shutdown and error handling live in one
place. It uses Playwright's synchronous API: the agent does one thing at a
time, so async would add complexity without any benefit.
"""

from contextlib import suppress
from types import TracebackType
from typing import Self

from playwright.sync_api import Browser as PlaywrightBrowser
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Frame, Page, Playwright, sync_playwright

from web_goal_agent.config import BrowserConfig

# How long to wait for Chromium's own error page after a failed load.
ERROR_PAGE_WAIT_MS = 2_000


class BrowserError(Exception):
    """Raised when the browser can't start or a page can't be loaded."""


class Browser:
    """One Chromium instance with a single open page.

    Use it as a context manager so the browser is always closed::

        with Browser(config) as browser:
            browser.goto("http://localhost:8000")
    """

    def __init__(self, config: BrowserConfig) -> None:
        self._config = config
        self._playwright: Playwright | None = None
        self._browser: PlaywrightBrowser | None = None
        self._page: Page | None = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def start(self) -> None:
        """Launch Chromium and open a blank page."""
        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(headless=self._config.headless)
        except PlaywrightError as error:
            self.close()
            raise BrowserError(
                "Could not launch Chromium. Run `uv run playwright install chromium` first.\n"
                f"Details: {error.message}"
            ) from error
        self.new_session()

    def new_session(self) -> None:
        """Replace the current page with one in a brand-new browser context.

        A context is like a fresh browser profile: no cookies, no
        localStorage, no history. The eval runner starts each task this way
        so one task's cart can't leak into the next.
        """
        if self._browser is None:
            raise BrowserError("The browser is not running; use it inside a `with` block.")
        if self._page is not None:
            self._page.context.close()
        context = self._browser.new_context(
            viewport={
                "width": self._config.viewport_width,
                "height": self._config.viewport_height,
            }
        )
        context.set_default_timeout(self._config.timeout_ms)
        self._page = context.new_page()

    def close(self) -> None:
        """Close the browser and stop Playwright. Safe to call more than once."""
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._playwright is not None:
            self._playwright.stop()
            self._playwright = None
        self._page = None

    @property
    def page(self) -> Page:
        """The open page. Raises if the browser hasn't been started."""
        if self._page is None:
            raise BrowserError("The browser is not running; use it inside a `with` block.")
        return self._page

    def goto(self, url: str) -> None:
        """Load ``url`` and wait until the page has finished loading."""
        committed_urls: list[str] = []

        def record_commit(frame: Frame) -> None:
            if frame == self.page.main_frame:
                committed_urls.append(frame.url)

        self.page.on("framenavigated", record_commit)
        try:
            self.page.goto(url, wait_until="load")
        except PlaywrightError as error:
            if not any(_is_error_page(committed) for committed in committed_urls):
                self._wait_for_error_page()
            raise BrowserError(f"Could not load {url}: {error.message}") from error
        finally:
            self.page.remove_listener("framenavigated", record_commit)

    def _wait_for_error_page(self) -> None:
        """Let Chromium finish showing its error page after a failed load.

        Chromium starts loading its own error page a moment after a load
        fails. If we navigate again before that happens, the error page
        interrupts the new navigation, so we wait for it here.
        """
        # Not every failure shows an error page (e.g. a timeout), so give up quietly.
        with suppress(PlaywrightError):
            self.page.wait_for_event(
                "framenavigated",
                predicate=lambda frame: _is_error_page(frame.url),
                timeout=ERROR_PAGE_WAIT_MS,
            )


def _is_error_page(url: str) -> bool:
    return url.startswith("chrome-error://")

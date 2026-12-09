"""Tests for the browser's navigation guard: page loads outside the allowlist (R5.1).

The test server runs on 127.0.0.1, so ``localhost`` on the same port counts
as another domain, and nothing here needs the network.
"""

from collections.abc import Iterator

import pytest
from playwright.sync_api import Route

from web_goal_agent.browser import Browser
from web_goal_agent.safety.allowlist import Allowlist

ALLOWED = Allowlist(domains=("127.0.0.1",))


@pytest.fixture
def guarded(browser: Browser, pages_url: str) -> Iterator[Browser]:
    """The shared browser in a fresh session that may only load pages from 127.0.0.1."""
    browser.new_session()
    browser.guard_navigation(ALLOWED.allows)
    browser.goto(f"{pages_url}/offsite.html")
    yield browser
    browser.new_session()


def outside(pages_url: str) -> str:
    return pages_url.replace("127.0.0.1", "localhost") + "/simple.html"


def test_allowed_links_still_work(guarded: Browser, pages_url: str) -> None:
    """R5.1: the guard leaves page loads inside the allowlist alone."""
    guarded.page.click("#inside")
    guarded.page.wait_for_load_state("load")
    assert guarded.page.url == f"{pages_url}/simple.html"
    assert guarded.enforce_allowlist() == []


@pytest.mark.parametrize("selector", ["#outside", "#script", "#form button"])
def test_outside_page_loads_are_refused(guarded: Browser, pages_url: str, selector: str) -> None:
    """R5.1: a link, a scripted redirect or a form post to another domain never loads."""
    guarded.page.click(selector)
    guarded.page.wait_for_load_state("load")
    assert guarded.page.url == f"{pages_url}/offsite.html"
    assert guarded.enforce_allowlist() == [outside(pages_url)]
    assert guarded.enforce_allowlist() == [], "refusals are reported once"


def test_outside_popup_is_refused(guarded: Browser, pages_url: str) -> None:
    """R5.1: a link that opens a new tab on another domain doesn't load either."""
    guarded.page.click("#popup")
    guarded.page.wait_for_timeout(300)
    open_urls = [page.url for page in guarded.page.context.pages]
    assert not any(url.startswith("http://localhost") for url in open_urls)
    assert guarded.enforce_allowlist() == [outside(pages_url)]


def test_meta_refresh_to_outside_is_refused(guarded: Browser, pages_url: str) -> None:
    """R5.1: a page that refreshes itself to another domain stays put."""
    guarded.goto(f"{pages_url}/offsite-refresh.html")
    guarded.page.wait_for_timeout(300)
    assert guarded.page.url == f"{pages_url}/offsite-refresh.html"
    assert guarded.enforce_allowlist() == [outside(pages_url)]


def test_server_redirect_outside_is_undone(guarded: Browser, pages_url: str) -> None:
    """R5.1: a server redirect to another domain is caught where it lands, and undone."""

    def redirect_outside(route: Route) -> None:
        route.fulfill(status=302, headers={"Location": outside(pages_url)})

    # A page-level route answers first; the redirect it returns is followed
    # without passing through the guard's filter, like a real server's.
    guarded.page.route("**/redirect-out", redirect_outside)
    guarded.goto(f"{pages_url}/redirect-out")
    assert guarded.page.url == outside(pages_url)

    assert guarded.enforce_allowlist() == [outside(pages_url)]
    assert guarded.page.url == f"{pages_url}/offsite.html"


def test_without_a_guard_every_page_loads(browser: Browser, pages_url: str) -> None:
    """The guard is opt-in: a new session has none until the agent sets it."""
    browser.new_session()
    browser.goto(f"{pages_url}/offsite.html")
    browser.page.click("#outside")
    browser.page.wait_for_load_state("load")
    assert browser.page.url == outside(pages_url)
    assert browser.enforce_allowlist() == []

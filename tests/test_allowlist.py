"""Tests for the domain allowlist (R5.1, R4 policy_violation)."""

import pytest

from web_goal_agent.safety.allowlist import Allowlist, host_of

SHOP = Allowlist(domains=("shop.test", "127.0.0.1"))


@pytest.mark.parametrize(
    "url",
    [
        "https://shop.test/cart",
        "http://SHOP.TEST:8080/",
        "https://www.shop.test/",
        "https://a.b.shop.test/x",
        "http://127.0.0.1:53211/index.html",
    ],
)
def test_allowed_domains_and_their_subdomains(url: str) -> None:
    """R5.1: a domain allows itself and its subdomains, ignoring case and port."""
    assert SHOP.allows(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://shop.test.evil.test/",
        "https://notshop.test/",
        "https://evil.test/?next=shop.test",
        "http://127.0.0.2/",
        "javascript:alert(1)",
    ],
)
def test_look_alike_and_other_domains_are_refused(url: str) -> None:
    """R5.1: look-alike hosts, other hosts, and URLs without a host are not allowed."""
    assert not SHOP.allows(url)


def test_empty_list_means_only_the_start_host() -> None:
    """R5.1: with no configured domains, only the start URL's host is allowed."""
    allowlist = Allowlist.for_run([], "http://127.0.0.1:8765/shop/index.html")
    assert allowlist.domains == ("127.0.0.1",)
    assert allowlist.allows("http://127.0.0.1:9999/other")
    assert not allowlist.allows("http://localhost:8765/")


def test_configured_domains_are_normalised() -> None:
    """R5.1: configured domains ignore case, spaces and a trailing dot."""
    allowlist = Allowlist.for_run([" Example.COM. ", ""], "https://example.com/")
    assert allowlist.domains == ("example.com",)


def test_host_of() -> None:
    assert host_of("https://Docs.Example.com.:443/a") == "docs.example.com"
    assert host_of("not a url") == ""

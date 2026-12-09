"""The domain allowlist: where the agent may navigate (SPEC.md R5.1).

A domain allows itself and its subdomains: "example.com" allows
"docs.example.com" but not "example.com.evil.test" or "notexample.com".
Ports are ignored. An empty configured list means "only the start URL's
host", so a run can't wander off the site it was pointed at.

The agent checks `navigate` actions against it before they run, and the
browser applies it to every page load (clicks, scripts, forms, redirects);
see ``Browser.guard_navigation``.
"""

from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict

from web_goal_agent.config import ConfigError


class Allowlist(BaseModel):
    """The domains a run may visit."""

    model_config = ConfigDict(frozen=True)

    domains: tuple[str, ...]

    @classmethod
    def for_run(cls, configured: list[str], start_url: str) -> "Allowlist":
        """The configured domains, or just the start URL's host if none are configured."""
        domains = [domain.strip().lower().rstrip(".") for domain in configured if domain.strip()]
        return cls(domains=tuple(domains) or (host_of(start_url),))

    def allows(self, url: str) -> bool:
        host = host_of(url)
        return any(host == domain or host.endswith("." + domain) for domain in self.domains)

    def describe(self) -> str:
        return ", ".join(self.domains)


def allowlist_for_start(configured: list[str], start_url: str) -> Allowlist:
    """The run's allowlist. Raises ConfigError if it doesn't allow the start URL itself,
    since that's a configuration mistake rather than something the agent did."""
    allowlist = Allowlist.for_run(configured, start_url)
    if not allowlist.allows(start_url):
        raise ConfigError(
            f"The start URL's domain ({host_of(start_url) or start_url}) is not in "
            f"allowed_domains ({allowlist.describe()})."
        )
    return allowlist


def host_of(url: str) -> str:
    """The lower-case host name of ``url``, without port or trailing dot."""
    return (urlparse(url).hostname or "").rstrip(".")

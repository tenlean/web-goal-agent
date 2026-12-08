"""The domain allowlist: where the agent may navigate (SPEC.md R5.1).

A domain allows itself and its subdomains: "example.com" allows
"docs.example.com" but not "example.com.evil.test" or "notexample.com".
Ports are ignored. An empty configured list means "only the start URL's
host", so a run can't wander off the site it was pointed at.

M4 applies this to `navigate` actions. M5 extends it to clicks and
redirects that leave the allowed domains.
"""

from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict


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


def host_of(url: str) -> str:
    """The lower-case host name of ``url``, without port or trailing dot."""
    return (urlparse(url).hostname or "").rstrip(".")

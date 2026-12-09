"""Tests for serving the local test sites (N5, R7.5)."""

import socket
import urllib.request
from pathlib import Path

import pytest

from web_goal_agent.sites import SitesError, serve_directory


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_sites_can_be_served_on_a_fixed_port(tmp_path: Path) -> None:
    """R7.5: the eval serves the sites on the same port every run, so the page URLs in the
    model's prompts don't change between runs."""
    (tmp_path / "index.html").write_text("hello")
    port = free_port()
    for _ in range(2):  # the port can be used again straight after
        with serve_directory(tmp_path, port) as base_url:
            assert base_url == f"http://127.0.0.1:{port}"
            assert urllib.request.urlopen(f"{base_url}/index.html").read() == b"hello"


def test_a_port_in_use_is_a_clear_error(tmp_path: Path) -> None:
    with serve_directory(tmp_path) as base_url:
        taken = int(base_url.rsplit(":", 1)[1])
        with (
            pytest.raises(SitesError, match=rf"port {taken}: .*\[eval\] port"),
            serve_directory(tmp_path, taken),
        ):
            pass

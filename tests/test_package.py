"""Smoke test for the package itself."""

import web_goal_agent


def test_package_exposes_version() -> None:
    """The package is importable and reports its version."""
    assert web_goal_agent.__version__ == "0.1.0"

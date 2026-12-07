"""Load the agent's settings from ``agent.toml``.

All tunable settings live in one TOML file (SPEC.md N2). Each section maps
to a Pydantic model, so a typo or a wrong type fails loudly at start-up
instead of somewhere in the middle of a run.
"""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ConfigError(Exception):
    """Raised when the config file is missing or invalid."""


class BrowserConfig(BaseModel):
    """How the Chromium browser is launched."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    headless: bool = True
    timeout_ms: int = Field(default=15_000, gt=0)
    viewport_width: int = Field(default=1280, gt=0)
    viewport_height: int = Field(default=800, gt=0)


class ObservationConfig(BaseModel):
    """How a page is turned into a text snapshot for the model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_chars: int = Field(default=6_000, gt=0)


class AgentConfig(BaseModel):
    """The whole contents of ``agent.toml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    browser: BrowserConfig = BrowserConfig()
    observation: ObservationConfig = ObservationConfig()


def load_config(path: Path) -> AgentConfig:
    """Read and validate the TOML config file at ``path``."""
    try:
        with path.open("rb") as file:
            raw = tomllib.load(file)
    except FileNotFoundError as error:
        raise ConfigError(f"Config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"Config file {path} is not valid TOML: {error}") from error

    try:
        return AgentConfig.model_validate(raw)
    except ValidationError as error:
        raise ConfigError(f"Config file {path} has invalid settings:\n{error}") from error

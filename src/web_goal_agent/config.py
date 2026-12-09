"""Load the agent's settings from ``agent.toml``.

All tunable settings live in one TOML file (SPEC.md N2). Each section maps
to a Pydantic model, so a typo or a wrong type fails loudly at start-up
instead of somewhere in the middle of a run.

A small *overlay* file can change a few settings on top of it, e.g. the
model under test in ``eval --compare`` (R7.5): its tables are merged into
the main file's, and its values win.
"""

import tomllib
from pathlib import Path
from typing import Any, Literal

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


class LoopConfig(BaseModel):
    """Limits and memory for the agent loop (SPEC.md R3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_steps: int = Field(default=20, gt=0)
    history_steps: int = Field(default=5, ge=0)
    max_verification_failures: int = Field(default=2, gt=0)
    stuck_repeats: int = Field(default=3, ge=2)
    max_seconds: float = Field(default=600, gt=0)
    max_cost_usd: float = Field(default=1.00, gt=0)
    max_tokens: int = Field(default=500_000, gt=0)
    max_navigation_failures: int = Field(default=3, gt=0)
    runs_dir: Path = Path("runs")


class SafetyConfig(BaseModel):
    """Rules the agent must never break (SPEC.md R5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Domains the agent may navigate to (and their subdomains). Empty means
    # only the start URL's host.
    allowed_domains: list[str] = []


class EvalConfig(BaseModel):
    """Where the eval suite finds its tasks and test sites (SPEC.md R7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tasks_dir: Path = Path("evals/tasks")
    sites_dir: Path = Path("sites")
    # Port the sites are served on; fixed so prompts don't change between runs. 0 = any.
    port: int = Field(default=0, ge=0, le=65_535)
    # Sampling for eval runs, so a rerun or a comparison makes the same choices.
    # None leaves the model's own default. Applied to local models only.
    temperature: float | None = Field(default=None, ge=0)
    seed: int | None = None
    # Unload the local model before each eval (and between the halves of --compare),
    # so no prompt cached by an earlier run carries over into this one.
    unload_model: bool = True
    # eval --compare: before the next configuration, pause cooldown_s if the GPU
    # is hotter than this, so heat from one run doesn't slow the next. None = never.
    cooldown_above_c: int | None = None
    cooldown_s: float = Field(default=600, ge=0)


class ModelConfig(BaseModel):
    """Which model provider the agent uses (SPEC.md R9.2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["anthropic", "ollama"] = "ollama"


class ModelPrice(BaseModel):
    """Price of one model in US dollars per million tokens (SPEC.md R9.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    cache_read_per_mtok: float = Field(ge=0)
    cache_write_per_mtok: float = Field(ge=0)


class AnthropicConfig(BaseModel):
    """Settings for Claude through the Anthropic API."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    max_tokens: int = Field(default=16_000, gt=0)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    refusal_fallback: bool = True
    send_screenshot: bool = False
    timeout_s: float = Field(default=120, gt=0)


class OllamaConfig(BaseModel):
    """Settings for a local model served by Ollama. The server address comes from
    the OLLAMA_HOST environment variable (default http://localhost:11434)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    think: bool = True
    context_tokens: int = Field(default=8_192, gt=0)
    send_screenshot: bool = False
    timeout_s: float = Field(default=300, gt=0)
    # Sampling; None leaves the model's default. eval sets them from [eval].
    temperature: float | None = Field(default=None, ge=0)
    seed: int | None = None


class ProvidersConfig(BaseModel):
    """Per-provider settings. A provider's section is only needed if it's used."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    anthropic: AnthropicConfig | None = None
    ollama: OllamaConfig | None = None


class AgentConfig(BaseModel):
    """The whole contents of ``agent.toml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    browser: BrowserConfig = BrowserConfig()
    observation: ObservationConfig = ObservationConfig()
    agent: LoopConfig = LoopConfig()
    eval: EvalConfig = EvalConfig()
    safety: SafetyConfig = SafetyConfig()
    model: ModelConfig = ModelConfig()
    providers: ProvidersConfig = ProvidersConfig()
    pricing: dict[str, ModelPrice] = {}


def with_eval_sampling(config: AgentConfig) -> AgentConfig:
    """``config`` with the ``[eval]`` temperature and seed applied to the local model.

    Claude isn't changed: current Claude models don't accept a temperature,
    and the Anthropic API has no seed.
    """
    ollama = config.providers.ollama
    if ollama is None:
        return config
    sampling = {"temperature": config.eval.temperature, "seed": config.eval.seed}
    providers = config.providers.model_copy(update={"ollama": ollama.model_copy(update=sampling)})
    return config.model_copy(update={"providers": providers})


def load_config(path: Path, overlay: Path | None = None) -> AgentConfig:
    """Read and validate the TOML config file at ``path``, with ``overlay``'s
    settings merged on top if one is given."""
    raw = _read_toml(path)
    source = str(path)
    if overlay is not None:
        raw = merge_tables(raw, _read_toml(overlay))
        source = f"{path} with {overlay}"
    try:
        return AgentConfig.model_validate(raw)
    except ValidationError as error:
        raise ConfigError(f"Config file {source} has invalid settings:\n{error}") from error


def merge_tables(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``overlay`` on top: tables are merged key by key, anything
    else in ``overlay`` replaces the value in ``base``."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_tables(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except FileNotFoundError as error:
        raise ConfigError(f"Config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"Config file {path} is not valid TOML: {error}") from error

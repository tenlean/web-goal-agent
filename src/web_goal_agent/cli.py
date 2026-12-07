"""Command-line interface: ``agent <command>`` (SPEC.md R8)."""

from pathlib import Path
from typing import Annotated

import typer

from web_goal_agent.browser import Browser, BrowserError
from web_goal_agent.config import AgentConfig, ConfigError, load_config
from web_goal_agent.observation.observe import observe

app = typer.Typer(
    help="A browser agent that works toward a plain-English goal.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOption = Annotated[Path, typer.Option("--config", help="Path to the agent.toml config file.")]
HeadedOption = Annotated[
    bool, typer.Option("--headed", help="Show the browser window instead of running headless.")
]


@app.callback()
def main() -> None:
    """A browser agent that works toward a plain-English goal."""


@app.command()
def snapshot(
    url: Annotated[str, typer.Argument(help="Page to open, e.g. http://localhost:8000.")],
    config_path: ConfigOption = Path("agent.toml"),
    headed: HeadedOption = False,
    max_chars: Annotated[
        int | None,
        typer.Option("--max-chars", min=1, help="Snapshot size budget; overrides the config."),
    ] = None,
    screenshot: Annotated[
        Path | None, typer.Option("--screenshot", help="Also save a PNG screenshot here.")
    ] = None,
) -> None:
    """Open URL and print what the agent would see: a numbered element list."""
    try:
        config = apply_overrides(load_config(config_path), headed=headed, max_chars=max_chars)
        with Browser(config.browser) as browser:
            browser.goto(url)
            observation = observe(browser.page, config.observation, screenshot)
    except (ConfigError, BrowserError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error

    typer.echo(f"URL: {observation.url}")
    typer.echo(f"Title: {observation.title}")
    typer.echo("")
    typer.echo(observation.snapshot.text)
    if observation.screenshot_path is not None:
        typer.echo(f"\nScreenshot saved to {observation.screenshot_path}", err=True)


def apply_overrides(config: AgentConfig, *, headed: bool, max_chars: int | None) -> AgentConfig:
    """Return ``config`` with command-line flags applied on top (SPEC.md N2)."""
    browser = config.browser
    observation = config.observation
    if headed:
        browser = browser.model_copy(update={"headless": False})
    if max_chars is not None:
        observation = observation.model_copy(update={"max_chars": max_chars})
    return config.model_copy(update={"browser": browser, "observation": observation})

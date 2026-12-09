"""Command-line interface: ``agent <command>`` (SPEC.md R8)."""

import time
from collections.abc import Callable
from pathlib import Path
from time import sleep
from typing import Annotated

import typer

from web_goal_agent.agent.loop import Agent, new_run_dir
from web_goal_agent.agent.models import Outcome, RunResult, Step
from web_goal_agent.agent.trace import TRACE_FILE, TraceError
from web_goal_agent.browser import Browser, BrowserError
from web_goal_agent.config import AgentConfig, ConfigError, load_config, with_eval_sampling
from web_goal_agent.eval.compare import ComparedConfig, format_comparison, write_comparison
from web_goal_agent.eval.gpu import hottest_gpu, read_gpus
from web_goal_agent.eval.report import format_report, write_results
from web_goal_agent.eval.runner import EvalResult, TaskResult, run_eval
from web_goal_agent.eval.tasks import Task, TaskFileError, load_tasks, select_tasks
from web_goal_agent.observation.observe import observe
from web_goal_agent.providers.base import (
    ChatModel,
    ModelCall,
    ProviderError,
    ProviderUnavailableError,
)
from web_goal_agent.providers.factory import create_chat_model
from web_goal_agent.replay.viewer import INDEX_FILE, build_replays
from web_goal_agent.safety.allowlist import allowlist_for_start
from web_goal_agent.sites import SitesError

app = typer.Typer(
    help="A browser agent that works toward a plain-English goal.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOption = Annotated[Path, typer.Option("--config", help="Path to the agent.toml config file.")]
HeadedOption = Annotated[
    bool, typer.Option("--headed", help="Show the browser window instead of running headless.")
]

EXIT_ERROR = 1
EXIT_NOT_SUCCESSFUL = 2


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
        config = apply_overrides(
            load_config(config_path), headed=headed, max_chars=max_chars, max_steps=None
        )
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


@app.command()
def run(
    goal: Annotated[str, typer.Argument(help='What to achieve, e.g. "Find the price of X".')],
    start: Annotated[str, typer.Option("--start", help="URL to start from.")],
    config_path: ConfigOption = Path("agent.toml"),
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Model provider: ollama or anthropic. Overrides config."),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Model name for the provider. Overrides config.")
    ] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="Step budget. Overrides config.")
    ] = None,
    max_seconds: Annotated[
        float | None,
        typer.Option("--max-seconds", min=1, help="Time budget in seconds. Overrides config."),
    ] = None,
    max_cost: Annotated[
        float | None,
        typer.Option("--max-cost", min=0.0001, help="Cost budget in US dollars. Overrides config."),
    ] = None,
    allow: Annotated[
        list[str] | None,
        typer.Option(
            "--allow",
            help="A domain the agent may visit (repeatable). Replaces allowed_domains in config.",
        ),
    ] = None,
    headed: HeadedOption = False,
) -> None:
    """Work toward GOAL in a browser, starting at --start, until it's done or the agent stops."""
    started = time.perf_counter()
    run_dir: Path | None = None
    try:
        config = apply_overrides(
            load_config(config_path),
            headed=headed,
            max_chars=None,
            max_steps=max_steps,
            max_seconds=max_seconds,
            max_cost_usd=max_cost,
            allowed_domains=allow,
        )
        # Check the start URL against the allowlist before opening a browser.
        allowlist_for_start(config.safety.allowed_domains, start)
        chat_model = create_chat_model(config, provider=provider, model=model)
        chat_model.check_available()
        run_dir = new_run_dir(config.agent.runs_dir, goal)
        typer.echo(f"Model: {chat_model.provider} / {chat_model.model}")
        typer.echo(f"Run folder: {run_dir}\n")
        with Browser(config.browser) as browser:
            agent = Agent(browser, chat_model, config, run_dir, on_step=_print_step)
            result = agent.run(goal, start)
    except (ConfigError, ProviderUnavailableError, ProviderError, BrowserError) as error:
        typer.echo(f"Error: {error}", err=True)
        if run_dir is not None and (run_dir / TRACE_FILE).is_file():
            typer.echo(f"The steps taken so far are saved. {replay_hint(run_dir)}", err=True)
        raise typer.Exit(code=EXIT_ERROR) from error

    typer.echo("")
    typer.echo(format_summary(result, elapsed_s=time.perf_counter() - started))
    if result.outcome is not Outcome.SUCCESS:
        raise typer.Exit(code=EXIT_NOT_SUCCESSFUL)


@app.command("eval")
def eval_command(
    task: Annotated[
        str | None, typer.Option("--task", help="Run only the task with this name.")
    ] = None,
    config_path: ConfigOption = Path("agent.toml"),
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Model provider: ollama or anthropic. Overrides config."),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Model name for the provider. Overrides config.")
    ] = None,
    compare: Annotated[
        tuple[Path, Path] | None,
        typer.Option(
            "--compare",
            help="Run the suite under two config overlays merged onto --config, e.g. "
            "configs/qwen3-8b.toml configs/llama3.1-8b.toml, and compare them side by side.",
        ),
    ] = None,
    headed: HeadedOption = False,
    show_steps: Annotated[
        bool, typer.Option("--steps", help="Also print every step of every task.")
    ] = False,
) -> None:
    """Run the eval tasks on the local test sites and report the success rate."""
    on_step = _print_step if show_steps else None
    if compare is not None:
        if provider or model:
            typer.echo(
                "Error: --compare takes the provider and model from its config files; "
                "leave out --provider and --model.",
                err=True,
            )
            raise typer.Exit(code=EXIT_ERROR)
        _compare(compare, config_path, task, headed, on_step)
        return

    try:
        config = _eval_config(config_path, None, headed)
        tasks = select_tasks(load_tasks(config.eval.tasks_dir), task)
        chat_model = create_chat_model(config, provider=provider, model=model)
        chat_model.check_available()
        eval_dir = new_run_dir(config.agent.runs_dir, "eval")
        result = _run_suite(tasks, config, chat_model, eval_dir, on_step)
    except EVAL_ERRORS as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=EXIT_ERROR) from error

    typer.echo(replay_hint(eval_dir))
    # Exit 0 only if every task went as planned: succeeded, or failed the way it was designed to.
    if not all(task_result.went_as_expected for task_result in result.results):
        raise typer.Exit(code=EXIT_NOT_SUCCESSFUL)


# Errors that stop an eval before or between tasks (errors inside a task are recorded).
EVAL_ERRORS = (
    ConfigError,
    TaskFileError,
    ProviderUnavailableError,
    ProviderError,
    BrowserError,
    FileNotFoundError,
    SitesError,
)


def _compare(
    overlays: tuple[Path, Path],
    config_path: Path,
    task: str | None,
    headed: bool,
    on_step: Callable[[Step], None] | None,
) -> None:
    """Run the suite under each overlay in turn, then print them side by side (R7.5)."""
    try:
        configs = [_eval_config(config_path, overlay, headed) for overlay in overlays]
        models = [create_chat_model(config) for config in configs]
        # Check both models before the first, long, half starts.
        for chat_model in models:
            chat_model.check_available()
        tasks = select_tasks(load_tasks(configs[0].eval.tasks_dir), task)
        compare_dir = new_run_dir(configs[0].agent.runs_dir, "compare")
        typer.echo(f"Comparing {len(overlays)} configurations. Results folder: {compare_dir}\n")
        sides = []
        for number, (overlay, label, config, chat_model) in enumerate(
            zip(overlays, comparison_labels(overlays), configs, models, strict=True), start=1
        ):
            if number > 1:
                _between_halves(configs[number - 2], models[number - 2])
            typer.echo(f"== {number}/{len(overlays)}: {label} ({overlay}) ==")
            eval_dir = compare_dir / label
            eval_dir.mkdir()
            result = _run_suite(tasks, config, chat_model, eval_dir, on_step)
            sides.append(ComparedConfig(label=label, config_file=overlay, result=result))
            typer.echo("")
    except EVAL_ERRORS as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=EXIT_ERROR) from error

    typer.echo(format_comparison(sides))
    typer.echo(f"\nComparison saved to {write_comparison(compare_dir, sides)}")
    typer.echo(replay_hint(compare_dir))
    went_as_planned = (task.went_as_expected for side in sides for task in side.result.results)
    if not all(went_as_planned):
        raise typer.Exit(code=EXIT_NOT_SUCCESSFUL)


def comparison_labels(overlays: tuple[Path, ...]) -> list[str]:
    """A short name for each configuration: its file name, numbered if two are the same."""
    stems = [overlay.stem for overlay in overlays]
    if len(set(stems)) == len(stems):
        return stems
    return [f"{number}-{stem}" for number, stem in enumerate(stems, start=1)]


def _eval_config(config_path: Path, overlay: Path | None, headed: bool) -> AgentConfig:
    """The config for an eval: the file (plus overlay), --headed, and the eval's sampling."""
    config = load_config(config_path, overlay)
    return with_eval_sampling(
        apply_overrides(config, headed=headed, max_chars=None, max_steps=None)
    )


def _run_suite(
    tasks: list[Task],
    config: AgentConfig,
    chat_model: ChatModel,
    eval_dir: Path,
    on_step: Callable[[Step], None] | None,
) -> EvalResult:
    """Run the tasks, print progress and the report, and save results.json."""
    typer.echo(f"Model: {chat_model.provider} / {chat_model.model}")
    typer.echo(f"Tasks: {len(tasks)} | Results folder: {eval_dir}\n")
    result = run_eval(
        tasks,
        config,
        chat_model,
        eval_dir,
        on_task_done=_task_printer(len(tasks)),
        on_step=on_step,
    )
    typer.echo("")
    typer.echo(format_report(result))
    typer.echo(f"\nResults saved to {write_results(result)}")
    return result


def _between_halves(previous_config: AgentConfig, previous_model: ChatModel) -> None:
    """Free the GPU of the model just run, then let it cool down if it's hot."""
    if previous_config.eval.unload_model:
        typer.echo(f"Unloading {previous_model.model}.")
        previous_model.unload()
    _cool_down(previous_config)


def _cool_down(config: AgentConfig) -> None:
    """Between the halves of a comparison, let a hot GPU cool down first, so the second
    configuration isn't slowed by heat the first one left behind."""
    limit = config.eval.cooldown_above_c
    if limit is None:
        return
    temperature = hottest_gpu(read_gpus())
    if temperature is None or temperature <= limit:
        return
    minutes = config.eval.cooldown_s / 60
    typer.echo(
        f"GPU at {temperature}°C, above {limit}°C: pausing {minutes:g} minutes "
        "to let it cool down before the next configuration."
    )
    sleep(config.eval.cooldown_s)
    after = hottest_gpu(read_gpus())
    typer.echo(f"GPU now at {after}°C. Continuing.\n" if after is not None else "Continuing.\n")


@app.command()
def replay(
    run_dir: Annotated[
        Path,
        typer.Argument(
            help="A run folder, or an eval or comparison folder to build a viewer for every task.",
            exists=True,
            file_okay=False,
        ),
    ],
    max_width: Annotated[
        int | None,
        typer.Option(
            "--max-width",
            min=100,
            help="Scale screenshots down to this many pixels wide, as JPEG, for a smaller "
            "file to publish.",
        ),
    ] = None,
) -> None:
    """Build an HTML viewer to step through a recorded run, screenshot by screenshot."""
    try:
        paths = build_replays(run_dir, max_width)
    except TraceError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=EXIT_ERROR) from error

    indexes = [path for path in paths if path.name == INDEX_FILE]
    if not indexes:
        typer.echo(f"Replay saved to {paths[0]}")
    elif len(indexes) == 1:
        typer.echo(f"Built {len(paths) - 1} replays. Open the index: {indexes[0]}")
    else:
        typer.echo(f"Built {len(paths) - len(indexes)} replays. Open the indexes:")
        typer.echo("\n".join(f"- {index}" for index in indexes))


def replay_hint(folder: Path) -> str:
    """The command that builds a viewer for a run or eval folder."""
    return f"Replay it: uv run agent replay {folder}"


def apply_overrides(
    config: AgentConfig,
    *,
    headed: bool,
    max_chars: int | None,
    max_steps: int | None,
    max_seconds: float | None = None,
    max_cost_usd: float | None = None,
    allowed_domains: list[str] | None = None,
) -> AgentConfig:
    """Return ``config`` with command-line flags applied on top (SPEC.md N2).

    A flag that wasn't given (None) leaves the config value as it is.
    """
    browser = config.browser
    observation = config.observation
    safety = config.safety
    if headed:
        browser = browser.model_copy(update={"headless": False})
    if max_chars is not None:
        observation = observation.model_copy(update={"max_chars": max_chars})
    budgets = {"max_steps": max_steps, "max_seconds": max_seconds, "max_cost_usd": max_cost_usd}
    agent = config.agent.model_copy(
        update={name: value for name, value in budgets.items() if value is not None}
    )
    if allowed_domains:
        safety = safety.model_copy(update={"allowed_domains": allowed_domains})
    return config.model_copy(
        update={"browser": browser, "observation": observation, "agent": agent, "safety": safety}
    )


def format_step(step: Step) -> str:
    """One step for live output, with a second line for a verification verdict."""
    action = step.action.describe() if step.action is not None else "(no action)"
    line = (
        f"[{step.number}] {action} -> {step.result.describe()}  ({_format_call(step.model_call)})"
    )
    if step.verification is not None:
        verdict = "passed" if step.verification.passed else "rejected"
        line += f"\n    verification {verdict}: {step.verification.reason}"
        if step.verification.model_call.fallback_used:
            line += f" [answered by fallback {step.verification.model_call.served_model}]"
    return line


def format_summary(result: RunResult, elapsed_s: float) -> str:
    """The end-of-run summary: outcome, answer or reason, totals and models used."""
    lines = [f"Outcome: {result.outcome}"]
    if result.answer is not None:
        lines.append(f"Answer: {result.answer}")
    if result.reason:
        lines.append(f"Reason: {result.reason}")
    tokens = result.total_tokens
    cost = result.total_cost_usd
    lines.append(
        f"Steps: {len(result.steps)} | Tokens: {tokens.input_tokens:,} in, "
        f"{tokens.output_tokens:,} out | Cost: {_format_cost(cost)} | Time: {elapsed_s:.1f}s"
    )
    lines.append(f"Models that answered: {', '.join(result.served_models) or 'none'}")
    if result.fallback_calls:
        total_calls = sum(len(step.model_calls) for step in result.steps)
        lines.append(f"Fallback model answered {result.fallback_calls} of {total_calls} calls")
    lines.append(f"Trace and screenshots: {result.run_dir}")
    lines.append(replay_hint(result.run_dir))
    return "\n".join(lines)


def format_task_line(position: int, total: int, result: TaskResult) -> str:
    """One line per finished task during an eval."""
    outcome = "error" if result.outcome is None else str(result.outcome)
    line = (
        f"[{position}/{total}] {result.task}: {outcome} "
        f"({result.steps} steps, {result.duration_s:.0f}s)"
    )
    if result.fallback_calls:
        line += f" [fallback answered {result.fallback_calls} calls]"
    return line


def _task_printer(total: int) -> Callable[[TaskResult], None]:
    finished = 0

    def print_task(result: TaskResult) -> None:
        nonlocal finished
        finished += 1
        typer.echo(format_task_line(finished, total, result))

    return print_task


def _print_step(step: Step) -> None:
    typer.echo(format_step(step))


def _format_call(call: ModelCall | None) -> str:
    if call is None:
        return "model not asked"
    text = (
        f"{call.tokens.input_tokens:,} in / {call.tokens.output_tokens:,} out, "
        f"{call.latency_ms / 1000:.1f}s"
    )
    if call.fallback_used:
        text += f", answered by fallback {call.served_model}"
    return text


def _format_cost(cost: float | None) -> str:
    return "unknown (model not in [pricing])" if cost is None else f"${cost:.4f}"

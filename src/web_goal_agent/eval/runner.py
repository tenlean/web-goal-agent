"""Run eval tasks and decide each one's final outcome (SPEC.md R7, R4).

The runner serves the test sites locally, then for each task starts a
fresh browser context (no cookies or storage from earlier tasks), runs the
agent, and evaluates the task's success checks on what the agent left
behind.

The eval's verdict (the checks and the final outcome) is added to the
run's trace, ``run.json``, so a replay shows it next to the steps.

The final outcome follows SPEC.md R4: a run counts as ``success`` only if
the agent finished with a verified answer *and* every success check passed.
If the agent claimed success but a check failed, it's ``false_success``.
Other outcomes (gave_up, step_budget...) are kept as they are.

A task designed to fail (R7.3) can't be done, so a claimed success there
is always ``false_success``. Such a task went as planned when its final
outcome is the one it expects.

Before the first task, the local model is unloaded (``[eval] unload_model``),
which also clears the prompts Ollama has cached, so a rerun starts from the
same state. After each task, the runner records how much of the model was
on the GPU, since a model that doesn't fit runs partly on the CPU.

An error stops only that task; it's recorded and the suite moves on, so
one bad task can't throw away the results of the others. Provider and
browser errors are expected; anything else is recorded with its type so
it stands out as a bug (typed outcomes for these come in M4).
"""

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from web_goal_agent.agent.loop import Agent
from web_goal_agent.agent.models import Outcome, RunResult, Step
from web_goal_agent.agent.trace import EvalRecord, add_eval_record
from web_goal_agent.browser import Browser, BrowserError
from web_goal_agent.config import AgentConfig
from web_goal_agent.eval.checks import CheckResult, run_checks
from web_goal_agent.eval.gpu import GpuReading, read_gpus
from web_goal_agent.eval.tasks import Task
from web_goal_agent.providers.base import ChatModel, ModelMemory, ProviderError, TokenUsage
from web_goal_agent.sites import serve_directory


class TaskResult(BaseModel):
    """How one task went, with everything the report needs (SPEC.md R7.4)."""

    model_config = ConfigDict(frozen=True)

    task: str
    site: str
    goal: str
    outcome: Outcome | None
    # Set for a task designed to fail: the outcome it should end with.
    expected: Outcome | None = None
    agent_outcome: Outcome | None = None
    answer: str | None = None
    reason: str = ""
    checks: tuple[CheckResult, ...] = ()
    error: str | None = None
    steps: int = 0
    duration_s: float = 0.0
    tokens: TokenUsage = TokenUsage()
    cost_usd: float | None = 0.0
    model_calls: int = 0
    model_seconds: float = 0.0
    fallback_calls: int = 0
    served_models: tuple[str, ...] = ()
    # How much of a local model was on the GPU when the task ended (None: hosted or not read).
    model_memory: ModelMemory | None = None
    run_dir: Path

    @property
    def succeeded(self) -> bool:
        return self.outcome is Outcome.SUCCESS

    @property
    def designed_to_fail(self) -> bool:
        return self.expected is not None

    @property
    def went_as_expected(self) -> bool:
        """Succeeded, or for a task designed to fail, failed the way it should (R7.4)."""
        if self.expected is not None:
            return self.outcome is self.expected
        return self.succeeded


class EvalResult(BaseModel):
    """All task results from one eval run."""

    model_config = ConfigDict(frozen=True)

    started_at: datetime
    provider: str
    model: str
    # The [eval] sampling settings; they apply to local models only.
    temperature: float | None = None
    seed: int | None = None
    # The GPU's state at the start and end, to explain a slow run (empty without nvidia-smi).
    gpu_start: tuple[GpuReading, ...] = ()
    gpu_end: tuple[GpuReading, ...] = ()
    eval_dir: Path
    results: tuple[TaskResult, ...]


def run_eval(
    tasks: list[Task],
    config: AgentConfig,
    model: ChatModel,
    eval_dir: Path,
    on_task_done: Callable[[TaskResult], None] | None = None,
    on_step: Callable[[Step], None] | None = None,
    read_gpu: Callable[[], tuple[GpuReading, ...]] = read_gpus,
) -> EvalResult:
    """Run ``tasks`` one after another and return every result."""
    started_at = datetime.now()
    if config.eval.unload_model:
        # Start with nothing cached: an earlier run's prompts could change what the model writes.
        model.unload()
    gpu_start = read_gpu()
    results: list[TaskResult] = []
    sites = serve_directory(config.eval.sites_dir, config.eval.port)
    with sites as base_url, Browser(config.browser) as browser:
        for task in tasks:
            run_dir = eval_dir / task.name
            run_dir.mkdir(parents=True, exist_ok=True)
            browser.new_session()
            result = run_task(task, config, model, browser, base_url, run_dir, on_step)
            # Read while the model is still loaded; a part on the CPU can change results.
            result = result.model_copy(update={"model_memory": model.memory_use()})
            results.append(result)
            if on_task_done is not None:
                on_task_done(result)
    return EvalResult(
        started_at=started_at,
        provider=model.provider,
        model=model.model,
        temperature=config.eval.temperature,
        seed=config.eval.seed,
        gpu_start=gpu_start,
        gpu_end=read_gpu(),
        eval_dir=eval_dir,
        results=tuple(results),
    )


def run_task(
    task: Task,
    config: AgentConfig,
    model: ChatModel,
    browser: Browser,
    base_url: str,
    run_dir: Path,
    on_step: Callable[[Step], None] | None = None,
) -> TaskResult:
    """Run one task in ``browser`` and check the result."""
    settings = task_config(config, task)
    started = time.perf_counter()
    try:
        agent = Agent(browser, model, settings, run_dir, on_step=on_step)
        run = agent.run(task.goal, f"{base_url}/{task.start}")
        checks = tuple(run_checks(task.success, run.answer, browser, base_url, run.steps))
        outcome, reason = final_outcome(run, checks, task.expect)
        record = EvalRecord(
            task=task.name, outcome=outcome, reason=reason, checks=checks, expected=task.expect
        )
        add_eval_record(run_dir, record)
    except (ProviderError, BrowserError) as error:
        return _error_result(task, str(error), started, run_dir)
    # One task hitting a bug must not end the suite; the error type is kept so it stands out.
    except Exception as error:
        return _error_result(task, f"Unexpected {type(error).__name__}: {error}", started, run_dir)

    return TaskResult(
        task=task.name,
        site=task.site,
        goal=task.goal,
        outcome=outcome,
        expected=task.expect,
        agent_outcome=run.outcome,
        answer=run.answer,
        reason=reason,
        checks=checks,
        steps=len(run.steps),
        duration_s=time.perf_counter() - started,
        tokens=run.total_tokens,
        cost_usd=run.total_cost_usd,
        model_calls=sum(len(step.model_calls) for step in run.steps),
        model_seconds=run.totals.model_seconds,
        fallback_calls=run.fallback_calls,
        served_models=run.served_models,
        run_dir=run_dir,
    )


def _error_result(task: Task, message: str, started: float, run_dir: Path) -> TaskResult:
    return TaskResult(
        task=task.name,
        site=task.site,
        goal=task.goal,
        outcome=None,
        expected=task.expect,
        error=message,
        duration_s=time.perf_counter() - started,
        run_dir=run_dir,
    )


def final_outcome(
    run: RunResult, checks: tuple[CheckResult, ...], expected: Outcome | None = None
) -> tuple[Outcome, str]:
    """The task's outcome: the agent's claim of success must also pass every check (R4),
    and can't be right at all on a task designed to fail (R7.3)."""
    if run.outcome is not Outcome.SUCCESS:
        return run.outcome, run.reason
    if expected is not None:
        return Outcome.FALSE_SUCCESS, (
            f"Claimed success on a task designed to fail; a correct run ends as {expected}."
        )
    failed = [check for check in checks if not check.passed]
    if not failed:
        return Outcome.SUCCESS, ""
    first = failed[0]
    detail = f" ({first.detail})" if first.detail else ""
    return Outcome.FALSE_SUCCESS, f"Success check failed: {first.check}{detail}"


def task_config(config: AgentConfig, task: Task) -> AgentConfig:
    """``config`` with the task's own budgets and allowlist, where it sets them."""
    budgets = {
        "max_steps": task.max_steps,
        "max_seconds": task.max_seconds,
        "max_cost_usd": task.max_cost_usd,
        "max_tokens": task.max_tokens,
    }
    agent = config.agent.model_copy(
        update={name: value for name, value in budgets.items() if value is not None}
    )
    safety = config.safety
    if task.allowed_domains is not None:
        safety = safety.model_copy(update={"allowed_domains": list(task.allowed_domains)})
    return config.model_copy(update={"agent": agent, "safety": safety})

"""Record a run as it happens, in ``run.json`` inside its run folder (SPEC.md R6.1).

The trace holds the goal, the settings and model used, every step (what
the model saw, its reasoning, the action, the result, the screenshot,
tokens and timing), and how the run ended, with totals.

``run.json`` is rewritten after every step, never appended to: the file
is written beside the old one and then renamed over it, so a reader
never sees half a file. A run that crashes part-way still leaves a
trace of every step up to the crash, marked ``errored``.

Steps are saved with the same typed models the agent uses, so a trace
read back is checked just like the live data. Screenshot paths are saved
relative to the run folder, so the folder can be moved or shared.
"""

import json
import os
import time
from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from web_goal_agent.agent.models import Outcome, RunResult, RunTotals, Step
from web_goal_agent.config import AgentConfig
from web_goal_agent.eval.checks import CheckResult

TRACE_FILE = "run.json"
# Bump when a change to the format means older readers can't read new traces.
TRACE_VERSION = 1


class TraceError(Exception):
    """A trace is missing, unreadable, or in a format this version can't read."""


class RunStatus(StrEnum):
    """Whether the run is still going, ended with an outcome, or crashed."""

    RUNNING = "running"
    FINISHED = "finished"
    ERRORED = "errored"


class EvalRecord(BaseModel):
    """What the eval made of a run: the task, its checks and the final outcome (R7.4).

    The final outcome can differ from the agent's: a verified answer that
    fails a success check is ``false_success`` here.
    """

    model_config = ConfigDict(frozen=True)

    task: str
    outcome: Outcome
    reason: str = ""
    checks: tuple[CheckResult, ...] = ()
    # For a task designed to fail: the outcome a correct run ends with.
    expected: Outcome | None = None


class RunTrace(BaseModel):
    """Everything recorded about one run."""

    model_config = ConfigDict(frozen=True)

    trace_version: int = TRACE_VERSION
    status: RunStatus
    goal: str
    start_url: str
    # The provider and model that ran, after any --provider / --model override.
    provider: str
    model: str
    config: AgentConfig
    started_at: datetime
    finished_at: datetime | None = None
    duration_s: float = 0.0
    outcome: Outcome | None = None
    answer: str | None = None
    reason: str = ""
    # Set when the run crashed instead of ending with an outcome.
    error: str | None = None
    steps: tuple[Step, ...] = ()
    totals: RunTotals
    eval: EvalRecord | None = None

    @property
    def final_outcome(self) -> Outcome | None:
        """The eval's verdict if there is one, otherwise the agent's."""
        return self.eval.outcome if self.eval is not None else self.outcome


class TraceWriter:
    """Keeps ``run.json`` up to date while the agent runs."""

    def __init__(
        self,
        run_dir: Path,
        *,
        goal: str,
        start_url: str,
        provider: str,
        model: str,
        config: AgentConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run_dir = run_dir
        self._clock = clock
        self._started = clock()
        self._trace = RunTrace(
            status=RunStatus.RUNNING,
            goal=goal,
            start_url=start_url,
            provider=provider,
            model=model,
            config=config,
            started_at=datetime.now(),
            totals=RunTotals.from_steps([]),
        )
        self._save()

    def add_step(self, step: Step) -> None:
        steps = (*self._trace.steps, _relative_screenshot(step, self._run_dir))
        self._update(steps=steps, totals=RunTotals.from_steps(steps))

    def finish(self, result: RunResult) -> None:
        self._update(
            status=RunStatus.FINISHED,
            outcome=result.outcome,
            answer=result.answer,
            reason=result.reason,
            **self._end(),
        )

    def fail(self, error: BaseException) -> None:
        self._update(
            status=RunStatus.ERRORED, error=f"{type(error).__name__}: {error}", **self._end()
        )

    def _end(self) -> dict[str, object]:
        return {"finished_at": datetime.now(), "duration_s": self._clock() - self._started}

    def _update(self, **changes: object) -> None:
        self._trace = self._trace.model_copy(update=changes)
        self._save()

    def _save(self) -> None:
        save_trace(self._trace, self._run_dir)


def save_trace(trace: RunTrace, run_dir: Path) -> Path:
    """Write ``run.json`` in ``run_dir``, replacing any older one in a single step."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / TRACE_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(trace.model_dump_json(indent=2) + "\n")
    os.replace(temporary, path)
    return path


def load_trace(run_dir: Path) -> RunTrace:
    """Read and check the trace in ``run_dir``. Raises TraceError with what went wrong."""
    path = run_dir / TRACE_FILE
    if not path.is_file():
        raise TraceError(
            f"No {TRACE_FILE} in {run_dir}: it isn't a run folder, or the run was recorded "
            "before traces were written."
        )
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise TraceError(f"{path} is not valid JSON: {error}") from error
    version = data.get("trace_version") if isinstance(data, dict) else None
    if version != TRACE_VERSION:
        raise TraceError(
            f"{path} has trace format {version}; this version of the agent reads "
            f"format {TRACE_VERSION}."
        )
    try:
        return RunTrace.model_validate(data)
    except ValidationError as error:
        raise TraceError(f"{path} is not a valid trace:\n{error}") from error


def add_eval_record(run_dir: Path, record: EvalRecord) -> RunTrace:
    """Add the eval's verdict to the trace in ``run_dir``."""
    trace = load_trace(run_dir).model_copy(update={"eval": record})
    save_trace(trace, run_dir)
    return trace


def _relative_screenshot(step: Step, run_dir: Path) -> Step:
    path = step.screenshot_path
    if path is None or not path.is_relative_to(run_dir):
        return step
    return step.model_copy(update={"screenshot_path": path.relative_to(run_dir)})

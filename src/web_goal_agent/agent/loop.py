"""The agent loop: observe, decide, validate, act, record (SPEC.md R3.1).

Each step:

1. **observe**: read the page and save a screenshot;
2. **decide**: ask the model for one action, with the goal, notes, recent
   steps and the page;
3. **validate**: check the tool call is a well-formed action that fits the
   current page;
4. **act**: run it in the browser, or handle extract / finish / give_up;
5. **record**: keep a Step with the action, result, reasoning and model call,
   and save it to the run's trace, ``run.json`` (R6.1).

If the page is a CAPTCHA, login wall or paywall, the run stops as `blocked`
before the model is asked anything: the agent never tries to get past one.

A `finish` answer is checked by a separate verification call before it's
accepted (R3.3). A rejected answer is shown to the model as an error so it
can keep working; after too many rejections the run ends as false_success.

Mistakes (no tool call, a bad element ID, a failed click) don't stop the run:
they're recorded as the step's result, and the model sees them next step.
The run stops when the model finishes or gives up, or the step budget runs out.
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from web_goal_agent.actions.execute import element_box, execute_action
from web_goal_agent.actions.models import (
    Action,
    ActionError,
    ActionResult,
    BrowserAction,
    ElementBox,
    ExtractAction,
    FinishAction,
    GiveUpAction,
    NavigateAction,
)
from web_goal_agent.actions.tools import InvalidActionError, action_tools, parse_action
from web_goal_agent.actions.validate import validate_action
from web_goal_agent.agent.models import Outcome, RunResult, Step, Verification
from web_goal_agent.agent.monitor import RunMonitor, Stop, page_fingerprint
from web_goal_agent.agent.prompt import SYSTEM_PROMPT, build_step_prompt
from web_goal_agent.agent.trace import TraceWriter
from web_goal_agent.agent.verify import verify_answer
from web_goal_agent.browser import Browser, BrowserError
from web_goal_agent.config import AgentConfig
from web_goal_agent.observation.blocking import detect_block
from web_goal_agent.observation.models import Observation
from web_goal_agent.observation.observe import observe
from web_goal_agent.providers.base import ChatModel, ChatRequest, ChatResponse
from web_goal_agent.safety.allowlist import Allowlist, allowlist_for_start, host_of
from web_goal_agent.safety.policy import check_policy

NO_TOOL_CALL_MESSAGE = "No tool was called. Reply by calling exactly one tool."
REFUSED_MESSAGE = "The model declined to continue with this request."


@dataclass(frozen=True)
class _Decision:
    """What happened to the model's choice at one step."""

    action: Action | None
    result: ActionResult
    stop: Stop | None = None
    verification: Verification | None = None
    target_box: ElementBox | None = None


@dataclass
class _StepInProgress:
    """What is known so far about the step being taken, in case the run crashes."""

    number: int
    started: float
    observation: Observation
    response: ChatResponse | None = None


@dataclass
class _RunState:
    """What the loop remembers between steps."""

    goal: str
    steps: list[Step]
    notes: list[str]
    allowlist: Allowlist
    rejected_answers: int = 0


class Agent:
    """Works toward one goal in one browser, one step at a time."""

    def __init__(
        self,
        browser: Browser,
        model: ChatModel,
        config: AgentConfig,
        run_dir: Path,
        on_step: Callable[[Step], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._browser = browser
        self._model = model
        self._config = config
        self._run_dir = run_dir
        self._on_step = on_step
        self._clock = clock
        self._in_progress: _StepInProgress | None = None

    def run(self, goal: str, start_url: str) -> RunResult:
        """Run until a stop condition and return the outcome with every step.

        The run is recorded in ``run.json`` in the run folder as it goes
        (R6.1). If the run crashes, the step it was in is saved with what
        was known so far, the trace is marked errored, and the error is
        raised again.
        """
        trace = TraceWriter(
            self._run_dir,
            goal=goal,
            start_url=start_url,
            provider=self._model.provider,
            model=self._model.model,
            config=self._config,
            clock=self._clock,
        )
        self._in_progress = None
        try:
            result = self._run(goal, start_url, trace)
        except BaseException as error:
            crashed = self._crashed_step(error)
            if crashed is not None:
                trace.add_step(crashed)
            trace.fail(error)
            raise
        trace.finish(result)
        return result

    def _run(self, goal: str, start_url: str, trace: TraceWriter) -> RunResult:
        allowlist = allowlist_for_start(self._config.safety.allowed_domains, start_url)
        state = _RunState(goal=goal, steps=[], notes=[], allowlist=allowlist)
        self._browser.guard_navigation(allowlist.allows)
        start_failure = self._open_start_page(start_url, allowlist)
        if start_failure is not None:
            return self._result(state, start_url, start_failure)
        monitor = RunMonitor(self._config.agent, self._clock)

        number = 0
        while True:
            number += 1
            stop = monitor.before_step(number)
            if stop is not None:
                return self._result(state, start_url, stop)

            step, stop = self._take_step(state, number)
            self._in_progress = None
            state.steps.append(step)
            trace.add_step(step)
            if self._on_step is not None:
                self._on_step(step)
            # The agent's own decision (finish, give up) comes first; then the monitor's.
            stop = stop or monitor.after_step(step)
            if stop is not None:
                return self._result(state, start_url, stop)

    def _open_start_page(self, start_url: str, allowlist: Allowlist) -> Stop | None:
        """Load the start page, retrying; navigation_error if it never loads or
        redirects outside the allowlist."""
        attempts = self._config.agent.max_navigation_failures
        last_error: BrowserError | None = None
        for _ in range(attempts):
            try:
                self._browser.goto(start_url)
            except BrowserError as error:
                last_error = error
                continue
            refused = self._browser.enforce_allowlist()
            if not refused:
                return None
            return Stop(
                Outcome.NAVIGATION_ERROR,
                reason=f"The start page redirected to {refused[-1]}, which is not on the "
                f"allowlist ({allowlist.describe()}).",
            )
        return Stop(
            Outcome.NAVIGATION_ERROR,
            reason=f"Could not load the start page after {attempts} attempts. {last_error}",
        )

    def _take_step(self, state: _RunState, number: int) -> tuple[Step, Stop | None]:
        started = time.perf_counter()
        # A load refused between steps (e.g. a timer redirect) wasn't caused by
        # any action; the page simply stayed where it was.
        self._browser.enforce_allowlist()
        screenshot_path = self._run_dir / f"step-{number:03d}.png"
        observation = observe(self._browser.page, self._config.observation, screenshot_path)
        progress = _StepInProgress(number, started, observation)
        self._in_progress = progress

        # Check for a wall before the model sees the page, so it never acts on one.
        block = detect_block(self._browser.page)
        if block is not None:
            step = Step(
                number=number,
                url=observation.url,
                title=observation.title,
                page_fingerprint=page_fingerprint(observation),
                snapshot=observation.snapshot,
                action=None,
                result=ActionResult.failure(ActionError.BLOCKED, block.describe()),
                screenshot_path=screenshot_path,
                duration_ms=round((time.perf_counter() - started) * 1000),
            )
            return step, Stop(Outcome.BLOCKED, reason=block.describe())

        response = self._model.chat(self._request(state, observation, number))
        progress.response = response
        decision = self._handle(response, observation, state)

        step = Step(
            number=number,
            url=observation.url,
            title=observation.title,
            page_fingerprint=page_fingerprint(observation),
            snapshot=observation.snapshot,
            action=decision.action,
            result=decision.result,
            reasoning=response.text,
            model_call=response.call,
            verification=decision.verification,
            screenshot_path=screenshot_path,
            target_box=decision.target_box,
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return step, decision.stop

    def _crashed_step(self, error: BaseException) -> Step | None:
        """The step the run crashed in, with what it got to: the page it saw, and the
        model's reply and chosen action if the crash came after them."""
        progress = self._in_progress
        if progress is None:
            return None
        observation = progress.observation
        response = progress.response
        action = None
        if response is not None and response.tool_call is not None:
            try:
                action = parse_action(response.tool_call.name, response.tool_call.arguments)
            except InvalidActionError:
                action = None
        return Step(
            number=progress.number,
            url=observation.url,
            title=observation.title,
            page_fingerprint=page_fingerprint(observation),
            snapshot=observation.snapshot,
            action=action,
            result=ActionResult.failure(
                ActionError.CRASHED,
                f"The run crashed during this step: {type(error).__name__}: {error}",
            ),
            reasoning=response.text if response is not None else "",
            model_call=response.call if response is not None else None,
            screenshot_path=observation.screenshot_path,
            duration_ms=round((time.perf_counter() - progress.started) * 1000),
        )

    def _request(self, state: _RunState, observation: Observation, number: int) -> ChatRequest:
        history_size = self._config.agent.history_steps
        recent_steps = state.steps[-history_size:] if history_size else []
        image = None
        if self._model.accepts_images and observation.screenshot_path is not None:
            image = observation.screenshot_path.read_bytes()
        return ChatRequest(
            system=SYSTEM_PROMPT,
            user_text=build_step_prompt(
                state.goal,
                observation,
                recent_steps,
                state.notes,
                step_number=number,
                max_steps=self._config.agent.max_steps,
            ),
            tools=action_tools(),
            image_png=image,
        )

    def _handle(
        self, response: ChatResponse, observation: Observation, state: _RunState
    ) -> _Decision:
        """Validate the model's choice and carry it out."""
        if response.tool_call is None:
            message = REFUSED_MESSAGE if response.refused else NO_TOOL_CALL_MESSAGE
            return _Decision(None, ActionResult.failure(ActionError.NO_ACTION, message))

        try:
            action = parse_action(response.tool_call.name, response.tool_call.arguments)
        except InvalidActionError as error:
            return _Decision(None, ActionResult.failure(ActionError.INVALID_ACTION, str(error)))

        invalid = validate_action(action, observation)
        if invalid is not None:
            return _Decision(action, invalid)

        # Measured before anything runs, so a replay can outline it on the screenshot.
        box = element_box(self._browser.page, action)
        return replace(self._carry_out(action, observation, state), target_box=box)

    def _carry_out(self, action: Action, observation: Observation, state: _RunState) -> _Decision:
        """Check a valid action against the allowlist and policy, then run it."""
        if isinstance(action, NavigateAction) and not state.allowlist.allows(action.url):
            # Refused before the browser does anything, and the run ends (R5.1).
            reason = (
                f"Tried to open {action.url}, but {host_of(action.url)} is not on the "
                f"allowlist ({state.allowlist.describe()})."
            )
            result = ActionResult.failure(ActionError.FORBIDDEN, reason)
            return _Decision(action, result, Stop(Outcome.POLICY_VIOLATION, reason=reason))

        violation = check_policy(action, self._browser.page, observation)
        if violation is not None:
            # Never run, and the run ends: the model chose to do it (R5.2).
            result = ActionResult.failure(ActionError.FORBIDDEN, violation.message)
            stop = Stop(Outcome.POLICY_VIOLATION, reason=violation.message)
            return _Decision(action, result, stop)

        if isinstance(action, ExtractAction):
            state.notes.append(action.note)
            return _Decision(action, ActionResult.success("Saved the note."))
        if isinstance(action, GiveUpAction):
            stop = Stop(Outcome.GAVE_UP, reason=action.reason)
            return _Decision(action, ActionResult.success("Gave up."), stop)
        if isinstance(action, FinishAction):
            return self._check_answer(action, observation, state)
        return _Decision(action, self._act(action, state.allowlist))

    def _act(self, action: BrowserAction, allowlist: Allowlist) -> ActionResult:
        """Run a browser action. If it led to a page outside the allowlist, that load
        was refused; tell the model so it can try something else (R5.1)."""
        result = execute_action(self._browser, action)
        refused = self._browser.enforce_allowlist()
        if not refused:
            return result
        url = refused[-1]
        return ActionResult.failure(
            ActionError.FORBIDDEN,
            f"That led to {url}, but {host_of(url)} is not on the allowlist "
            f"({allowlist.describe()}), so the page load was blocked. You are still on "
            f"{self._browser.page.url}.",
        )

    def _check_answer(
        self, action: FinishAction, observation: Observation, state: _RunState
    ) -> _Decision:
        """Accept a finish only if verification passes (R3.3)."""
        verification = verify_answer(
            self._model, state.goal, action.answer, observation, state.notes
        )
        if verification.passed:
            stop = Stop(Outcome.SUCCESS, answer=action.answer)
            return _Decision(action, ActionResult.success("Answer verified."), stop, verification)

        state.rejected_answers += 1
        result = ActionResult.failure(
            ActionError.VERIFICATION_FAILED, f"The answer was rejected: {verification.reason}"
        )
        if state.rejected_answers < self._config.agent.max_verification_failures:
            return _Decision(action, result, None, verification)
        give_up = Stop(Outcome.FALSE_SUCCESS, answer=action.answer, reason=verification.reason)
        return _Decision(action, result, give_up, verification)

    def _result(self, state: _RunState, start_url: str, stop: Stop) -> RunResult:
        return RunResult(
            goal=state.goal,
            start_url=start_url,
            outcome=stop.outcome,
            answer=stop.answer,
            reason=stop.reason,
            steps=tuple(state.steps),
            run_dir=self._run_dir,
        )


def new_run_dir(runs_dir: Path, goal: str, now: datetime | None = None) -> Path:
    """Create and return a fresh folder like ``runs/20261208-142501-buy-a-blue-mug``."""
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", goal.lower()).strip("-")[:40].rstrip("-") or "run"
    run_dir = runs_dir / f"{timestamp}-{slug}"
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = runs_dir / f"{timestamp}-{slug}-{suffix}"
    run_dir.mkdir(parents=True)
    return run_dir

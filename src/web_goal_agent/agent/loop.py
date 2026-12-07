"""The agent loop: observe, decide, validate, act, record (SPEC.md R3.1).

Each step:

1. **observe**: read the page and save a screenshot;
2. **decide**: ask the model for one action, with the goal, notes, recent
   steps and the page;
3. **validate**: check the tool call is a well-formed action that fits the
   current page;
4. **act**: run it in the browser, or handle extract / finish / give_up;
5. **record**: keep a Step with the action, result, reasoning and model call.

Mistakes (no tool call, a bad element ID, a failed click) don't stop the run:
they're recorded as the step's result, and the model sees them next step.
The run stops when the model finishes or gives up, or the step budget runs out.
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from web_goal_agent.actions.execute import execute_action
from web_goal_agent.actions.models import (
    Action,
    ActionError,
    ActionResult,
    ExtractAction,
    FinishAction,
    GiveUpAction,
)
from web_goal_agent.actions.tools import InvalidActionError, action_tools, parse_action
from web_goal_agent.actions.validate import validate_action
from web_goal_agent.agent.models import Outcome, RunResult, Step
from web_goal_agent.agent.prompt import SYSTEM_PROMPT, build_step_prompt
from web_goal_agent.browser import Browser
from web_goal_agent.config import AgentConfig
from web_goal_agent.observation.models import Observation
from web_goal_agent.observation.observe import observe
from web_goal_agent.providers.base import ChatModel, ChatRequest, ChatResponse

NO_TOOL_CALL_MESSAGE = "No tool was called. Reply by calling exactly one tool."
REFUSED_MESSAGE = "The model declined to continue with this request."


@dataclass(frozen=True)
class _Stop:
    """Why the loop should end after the current step."""

    outcome: Outcome
    answer: str | None = None
    reason: str = ""


@dataclass
class _RunState:
    """What the loop remembers between steps."""

    goal: str
    steps: list[Step]
    notes: list[str]


class Agent:
    """Works toward one goal in one browser, one step at a time."""

    def __init__(
        self,
        browser: Browser,
        model: ChatModel,
        config: AgentConfig,
        run_dir: Path,
        on_step: Callable[[Step], None] | None = None,
    ) -> None:
        self._browser = browser
        self._model = model
        self._config = config
        self._run_dir = run_dir
        self._on_step = on_step

    def run(self, goal: str, start_url: str) -> RunResult:
        """Run until a stop condition and return the outcome with every step."""
        self._browser.goto(start_url)
        state = _RunState(goal=goal, steps=[], notes=[])
        max_steps = self._config.agent.max_steps

        for number in range(1, max_steps + 1):
            step, stop = self._take_step(state, number)
            state.steps.append(step)
            if self._on_step is not None:
                self._on_step(step)
            if stop is not None:
                return self._result(state, start_url, stop)

        return self._result(
            state,
            start_url,
            _Stop(Outcome.STEP_BUDGET, reason=f"Reached the limit of {max_steps} steps."),
        )

    def _take_step(self, state: _RunState, number: int) -> tuple[Step, _Stop | None]:
        started = time.perf_counter()
        screenshot_path = self._run_dir / f"step-{number:03d}.png"
        observation = observe(self._browser.page, self._config.observation, screenshot_path)

        response = self._model.chat(self._request(state, observation, number))
        action, result, stop = self._handle(response, observation, state)

        step = Step(
            number=number,
            url=observation.url,
            title=observation.title,
            action=action,
            result=result,
            reasoning=response.text,
            model_call=response.call,
            screenshot_path=screenshot_path,
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return step, stop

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
    ) -> tuple[Action | None, ActionResult, _Stop | None]:
        """Validate the model's choice and carry it out."""
        if response.tool_call is None:
            message = REFUSED_MESSAGE if response.refused else NO_TOOL_CALL_MESSAGE
            return None, ActionResult.failure(ActionError.NO_ACTION, message), None

        try:
            action = parse_action(response.tool_call.name, response.tool_call.arguments)
        except InvalidActionError as error:
            return None, ActionResult.failure(ActionError.INVALID_ACTION, str(error)), None

        invalid = validate_action(action, observation)
        if invalid is not None:
            return action, invalid, None

        if isinstance(action, ExtractAction):
            state.notes.append(action.note)
            return action, ActionResult.success("Saved the note."), None
        if isinstance(action, GiveUpAction):
            return (
                action,
                ActionResult.success("Gave up."),
                _Stop(Outcome.GAVE_UP, reason=action.reason),
            )
        if isinstance(action, FinishAction):
            return (
                action,
                ActionResult.success("Finished."),
                _Stop(Outcome.SUCCESS, answer=action.answer),
            )
        return action, execute_action(self._browser, action), None

    def _result(self, state: _RunState, start_url: str, stop: _Stop) -> RunResult:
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

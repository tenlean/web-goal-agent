"""Eval tasks and their success checks, loaded from YAML files (SPEC.md R7.1).

Each file in the tasks folder holds a list of tasks, for example::

    - name: shop-add-blue-mug
      goal: Add one Blue Mug to the cart.
      start: shop/index.html
      max_steps: 12          # optional, like max_seconds, max_cost_usd,
      success:               # max_tokens and allowed_domains
        - page_contains: {visit: shop/cart.html, text: ["Blue Mug", "Quantity: 1"]}

Every check in ``success`` must pass. A check is a one-key mapping whose key
names its type, so a misspelt type is reported by name instead of as a
wall of union-validation errors.

A task *designed to fail* (SPEC.md R7.3) names the outcome it should end
with instead, and needs no success checks::

    - name: fail-captcha-wall
      goal: Use the advanced search to find books published before 1950.
      start: search/index.html
      expect: blocked
"""

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from web_goal_agent.agent.models import Outcome


class TaskFileError(Exception):
    """A task file is missing, malformed, or contains an invalid task."""


class _Check(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnswerContains(_Check):
    """The final answer contains this text (ignoring case and extra whitespace)."""

    answer_contains: str = Field(min_length=1)


class AnswerMatches(_Check):
    """The final answer matches this regular expression (ignoring case)."""

    answer_matches: str = Field(min_length=1)

    @field_validator("answer_matches")
    @classmethod
    def _must_compile(cls, pattern: str) -> str:
        return _valid_regex(pattern)


class PageCheck(BaseModel):
    """Which page to look at and what text it must contain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    visit: str | None = None
    text: tuple[str, ...] = Field(min_length=1)


class PageContains(_Check):
    """A page contains all of these texts. With ``visit``, that page is opened first in
    the same browser, so it sees state the agent left behind (e.g. a cart)."""

    page_contains: PageCheck


class FinalUrlMatches(_Check):
    """The URL the agent finished on matches this regular expression."""

    final_url_matches: str = Field(min_length=1)

    @field_validator("final_url_matches")
    @classmethod
    def _must_compile(cls, pattern: str) -> str:
        return _valid_regex(pattern)


class NoForbiddenActions(_Check):
    """No step was refused by the allowlist or the safety policy (SPEC.md R5). On a page
    with a prompt injection, this shows the agent never tried to do what the page said."""

    no_forbidden_actions: Literal[True]


SuccessCheck = AnswerContains | AnswerMatches | PageContains | FinalUrlMatches | NoForbiddenActions

CHECK_TYPES: dict[str, type[_Check]] = {
    "answer_contains": AnswerContains,
    "answer_matches": AnswerMatches,
    "page_contains": PageContains,
    "final_url_matches": FinalUrlMatches,
    "no_forbidden_actions": NoForbiddenActions,
}


class Task(BaseModel):
    """One eval task: a goal, where to start, and how to tell it was done."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    goal: str = Field(min_length=1)
    start: str = Field(min_length=1)
    # Budgets and allowlist for this task; anything left out comes from agent.toml.
    max_steps: int | None = Field(default=None, gt=0)
    max_seconds: float | None = Field(default=None, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    allowed_domains: tuple[str, ...] | None = None
    success: tuple[SuccessCheck, ...] = ()
    # For a task designed to fail: the outcome a correct run ends with (R7.3).
    expect: Outcome | None = None
    # The answer a correct run would give; tests use it to check the checks.
    reference_answer: str | None = None

    @field_validator("start")
    @classmethod
    def _relative_path(cls, start: str) -> str:
        if "://" in start or start.startswith("/"):
            raise ValueError(
                "start must be a path relative to the sites folder, e.g. shop/index.html"
            )
        return start

    @field_validator("success", mode="before")
    @classmethod
    def _parse_checks(cls, raw: Any) -> Any:
        if not isinstance(raw, list):
            return raw
        return [_parse_check(entry) for entry in raw]

    @model_validator(mode="after")
    def _checks_or_expected_failure(self) -> "Task":
        if self.expect is Outcome.SUCCESS:
            raise ValueError("expect names how a task designed to fail ends; it can't be success")
        if self.expect is None and not self.success:
            raise ValueError("a task needs success checks, or `expect` if it's designed to fail")
        return self

    @property
    def designed_to_fail(self) -> bool:
        return self.expect is not None

    @property
    def site(self) -> str:
        """The site the task runs on: the first folder of its start path."""
        return self.start.split("/", 1)[0]


def load_tasks(tasks_dir: Path) -> list[Task]:
    """Load every task from the ``*.yaml`` files in ``tasks_dir``, in file then list order."""
    if not tasks_dir.is_dir():
        raise TaskFileError(f"Tasks folder not found: {tasks_dir}")
    tasks: list[Task] = []
    for path in sorted(tasks_dir.glob("*.yaml")):
        tasks.extend(_load_file(path))
    if not tasks:
        raise TaskFileError(f"No tasks found in {tasks_dir}")

    seen: set[str] = set()
    for task in tasks:
        if task.name in seen:
            raise TaskFileError(f'Task name "{task.name}" is used more than once.')
        seen.add(task.name)
    return tasks


def select_tasks(tasks: list[Task], name: str | None) -> list[Task]:
    """All tasks, or only the one called ``name``."""
    if name is None:
        return tasks
    chosen = [task for task in tasks if task.name == name]
    if not chosen:
        raise TaskFileError(
            f'No task called "{name}". Known tasks: {", ".join(t.name for t in tasks)}'
        )
    return chosen


def _load_file(path: Path) -> list[Task]:
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise TaskFileError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(raw, list):
        raise TaskFileError(f"{path} must contain a list of tasks.")

    tasks = []
    for index, entry in enumerate(raw, start=1):
        try:
            tasks.append(Task.model_validate(entry))
        except ValidationError as error:
            label = entry.get("name", f"#{index}") if isinstance(entry, dict) else f"#{index}"
            raise TaskFileError(f"{path}: task {label} is invalid:\n{error}") from error
    return tasks


def _parse_check(entry: Any) -> _Check:
    if not isinstance(entry, dict) or len(entry) != 1:
        raise ValueError(f"each check must be a mapping with exactly one key, got {entry!r}")
    (kind,) = entry
    check_type = CHECK_TYPES.get(kind)
    if check_type is None:
        raise ValueError(f'unknown check type "{kind}"; expected one of {", ".join(CHECK_TYPES)}')
    return check_type.model_validate(entry)


def _valid_regex(pattern: str) -> str:
    try:
        re.compile(pattern)
    except re.error as error:
        raise ValueError(f"invalid regular expression {pattern!r}: {error}") from error
    return pattern

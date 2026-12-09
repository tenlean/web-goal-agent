"""Tests for loading eval tasks from YAML (R7.1)."""

from pathlib import Path

import pytest

from web_goal_agent.agent.models import Outcome
from web_goal_agent.eval.tasks import (
    AnswerContains,
    AnswerMatches,
    FinalUrlMatches,
    NoForbiddenActions,
    PageCheck,
    PageContains,
    TaskFileError,
    load_tasks,
    select_tasks,
)

VALID = """
- name: shop-blue-mug-price
  goal: What is the price of the Blue Mug?
  start: shop/index.html
  max_steps: 8
  reference_answer: $12.50
  success:
    - answer_contains: "12.50"
    - answer_matches: '\\$\\s*12\\.50'
- name: shop-add-blue-mug
  goal: Add one Blue Mug to the cart.
  start: shop/index.html
  success:
    - page_contains: {visit: shop/cart.html, text: ["Blue Mug", "Quantity: 1"]}
    - final_url_matches: "shop/"
    - no_forbidden_actions: true
"""


def write(tmp_path: Path, text: str, name: str = "tasks.yaml") -> Path:
    (tmp_path / name).write_text(text)
    return tmp_path


def test_tasks_load_with_typed_checks(tmp_path: Path) -> None:
    """R7.1: a task has a goal, start URL, budget and typed success checks."""
    first, second = load_tasks(write(tmp_path, VALID))

    assert first.name == "shop-blue-mug-price"
    assert first.start == "shop/index.html"
    assert first.site == "shop"
    assert first.max_steps == 8
    assert first.reference_answer == "$12.50"
    assert first.success == (
        AnswerContains(answer_contains="12.50"),
        AnswerMatches(answer_matches=r"\$\s*12\.50"),
    )
    assert second.max_steps is None
    assert second.success == (
        PageContains(
            page_contains=PageCheck(visit="shop/cart.html", text=("Blue Mug", "Quantity: 1"))
        ),
        FinalUrlMatches(final_url_matches="shop/"),
        NoForbiddenActions(no_forbidden_actions=True),
    )


def test_tasks_can_set_budgets_and_allowlist(tmp_path: Path) -> None:
    """R7.1: a task may set its own time, cost and token budgets and allowlist."""
    text = VALID.replace(
        "  max_steps: 8\n",
        "  max_steps: 8\n  max_seconds: 120\n  max_cost_usd: 0.25\n  max_tokens: 40000\n"
        "  allowed_domains: [127.0.0.1, docs.test]\n",
    )
    first, second = load_tasks(write(tmp_path, text))
    assert (first.max_seconds, first.max_cost_usd, first.max_tokens) == (120, 0.25, 40_000)
    assert first.allowed_domains == ("127.0.0.1", "docs.test")
    assert second.max_seconds is None
    assert second.allowed_domains is None


def test_designed_to_fail_task_names_its_expected_outcome(tmp_path: Path) -> None:
    """R7.3: a task designed to fail says how it should end, and needs no success checks."""
    folder = write(
        tmp_path, "- name: fail-captcha\n  goal: g\n  start: search/index.html\n  expect: blocked\n"
    )
    (loaded,) = load_tasks(folder)
    assert loaded.expect is Outcome.BLOCKED
    assert loaded.designed_to_fail
    assert loaded.success == ()


def test_files_load_in_name_order(tmp_path: Path) -> None:
    """R7.1: tasks from several files load in a stable order."""
    write(tmp_path, VALID.replace("shop-", "b-"), "b.yaml")
    write(tmp_path, VALID.replace("shop-", "a-"), "a.yaml")
    assert [task.name for task in load_tasks(tmp_path)][:2] == [
        "a-blue-mug-price",
        "a-add-blue-mug",
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "- name: x\n  goal: g\n  start: a.html\n  success:\n    - answer_has: x\n",
            'unknown check type "answer_has"',
        ),
        ("- name: x\n  goal: g\n  start: a.html\n  success: []\n", "needs success checks"),
        ("- name: x\n  start: a.html\n  success:\n    - answer_contains: x\n", "goal"),
        ("- name: x\n  goal: g\n  start: a.html\n", "needs success checks"),
        ("- name: x\n  goal: g\n  start: a.html\n  expect: success\n", "can't be success"),
        ("- name: x\n  goal: g\n  start: a.html\n  expect: lost\n", "expect"),
        (
            "- name: x\n  goal: g\n  start: http://evil.test/\n"
            "  success:\n    - answer_contains: x\n",
            "relative",
        ),
        (
            "- name: x\n  goal: g\n  start: a.html\n  success:\n    - answer_matches: '('\n",
            "invalid regular expression",
        ),
        (
            "- name: Bad Name\n  goal: g\n  start: a.html\n  success:\n    - answer_contains: x\n",
            "name",
        ),
        ("- name: x\n  goal: g\n  start: a.html\n  succes:\n    - answer_contains: x\n", "succes"),
        ("name: x\n", "must contain a list of tasks"),
        ("- [unclosed\n", "not valid YAML"),
    ],
)
def test_invalid_task_files_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    """R7.1: a mistake in a task file fails at load time with a message naming the problem."""
    with pytest.raises(TaskFileError, match=message):
        load_tasks(write(tmp_path, text))


def test_duplicate_names_are_rejected(tmp_path: Path) -> None:
    """R7.1: task names must be unique so --task and reports are unambiguous."""
    write(tmp_path, VALID, "a.yaml")
    write(tmp_path, VALID, "b.yaml")
    with pytest.raises(TaskFileError, match="used more than once"):
        load_tasks(tmp_path)


def test_missing_or_empty_folder_is_rejected(tmp_path: Path) -> None:
    """R7.1: an eval with no tasks is an error, not an empty success."""
    with pytest.raises(TaskFileError, match="not found"):
        load_tasks(tmp_path / "missing")
    with pytest.raises(TaskFileError, match="No tasks"):
        load_tasks(tmp_path)


def test_select_one_task_by_name(tmp_path: Path) -> None:
    """R8: `eval --task NAME` runs just that task, and a wrong name lists the real ones."""
    tasks = load_tasks(write(tmp_path, VALID))
    assert [t.name for t in select_tasks(tasks, "shop-add-blue-mug")] == ["shop-add-blue-mug"]
    assert select_tasks(tasks, None) == tasks
    with pytest.raises(TaskFileError, match="shop-blue-mug-price, shop-add-blue-mug"):
        select_tasks(tasks, "nope")

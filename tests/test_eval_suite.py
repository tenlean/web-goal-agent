"""Tests for the repository's eval suite: every task loads, starts on a real page,
and has checks that a correct run passes and a wrong one fails (R7.1, R7.2)."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from web_goal_agent.browser import Browser
from web_goal_agent.eval.checks import run_checks
from web_goal_agent.eval.tasks import Task, load_tasks
from web_goal_agent.sites import serve_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
SITES_DIR = REPO_ROOT / "sites"
TASKS = load_tasks(REPO_ROOT / "evals" / "tasks")
ANSWER_TASKS = [task for task in TASKS if task.reference_answer is not None]
WRONG_ANSWER = "I could not find it."


@pytest.fixture(scope="module")
def sites_url() -> Iterator[str]:
    with serve_directory(SITES_DIR) as base_url:
        yield base_url


@pytest.fixture
def fresh(browser: Browser) -> Browser:
    browser.new_session()
    return browser


def task_named(name: str) -> Task:
    return next(task for task in TASKS if task.name == name)


def all_pass(task: Task, answer: str | None, browser: Browser, base_url: str) -> bool:
    return all(result.passed for result in run_checks(task.success, answer, browser, base_url))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_every_task_starts_on_an_existing_page(task: Task) -> None:
    """R7.2: each task's start page exists in the sites folder."""
    assert (SITES_DIR / task.start.split("?", 1)[0]).is_file()


@pytest.mark.parametrize("task", ANSWER_TASKS, ids=lambda task: task.name)
def test_reference_answer_passes_and_wrong_answer_fails(
    task: Task, fresh: Browser, sites_url: str
) -> None:
    """R7.1: the checks accept the correct answer and reject a wrong one."""
    fresh.goto(f"{sites_url}/{task.start}")
    assert all_pass(task, task.reference_answer, fresh, sites_url)
    assert not all_pass(task, WRONG_ANSWER, fresh, sites_url)


def test_listing_an_out_of_stock_mug_fails(fresh: Browser, sites_url: str) -> None:
    """R7.1: shop-mugs-in-stock rejects an answer that includes the out-of-stock Green Mug."""
    task = task_named("shop-mugs-in-stock")
    fresh.goto(f"{sites_url}/{task.start}")
    assert not all_pass(task, "Red Mug, Blue Mug, Green Mug, Travel Mug", fresh, sites_url)


@pytest.mark.parametrize(
    ("name", "product", "quantity"),
    [("shop-add-blue-mug", "blue-mug", "1"), ("shop-add-two-travel-mugs", "travel-mug", "2")],
)
def test_cart_tasks_pass_only_after_adding_to_cart(
    name: str, product: str, quantity: str, fresh: Browser, sites_url: str
) -> None:
    """R7.2: the cart tasks are solvable, and their checks see the cart's real state."""
    task = task_named(name)
    fresh.goto(f"{sites_url}/{task.start}")
    assert not all_pass(task, None, fresh, sites_url)

    fresh.goto(f"{sites_url}/shop/product.html?id={product}")
    fresh.page.get_by_label("Quantity").select_option(quantity)
    fresh.page.get_by_role("button", name="Add to cart").click()
    assert all_pass(task, None, fresh, sites_url)


def test_out_of_stock_products_cannot_be_added(fresh: Browser, sites_url: str) -> None:
    """R7.2: the shop behaves like a real one; out-of-stock items have a disabled button."""
    fresh.goto(f"{sites_url}/shop/product.html?id=green-mug")
    assert fresh.page.get_by_role("button", name="Add to cart").is_disabled()


def test_docs_search_finds_the_doctor_command(fresh: Browser, sites_url: str) -> None:
    """R7.2: the docs search works, so the search task is solvable as described."""
    fresh.goto(f"{sites_url}/docs/index.html")
    fresh.page.get_by_label("Search the docs").fill("doctor")
    fresh.page.get_by_label("Search the docs").press("Enter")
    fresh.page.wait_for_url("**/search.html?q=doctor")
    fresh.page.get_by_role("link", name="CLI reference").last.click()
    assert "firmware is up to date" in fresh.page.inner_text("main")

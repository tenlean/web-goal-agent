"""Tests for evaluating success checks against the answer and browser state (R7.1, R4)."""

import pytest

from web_goal_agent.actions.models import ActionError, ActionResult, ClickAction
from web_goal_agent.agent.models import Step
from web_goal_agent.browser import Browser
from web_goal_agent.eval.checks import describe, run_checks
from web_goal_agent.eval.tasks import (
    AnswerContains,
    AnswerMatches,
    FinalUrlMatches,
    NoForbiddenActions,
    PageCheck,
    PageContains,
    SuccessCheck,
)


@pytest.fixture
def on_state_page(browser: Browser, pages_url: str) -> Browser:
    browser.goto(f"{pages_url}/state.html")
    browser.page.evaluate("localStorage.clear()")
    browser.page.reload()
    return browser


def passed(check: SuccessCheck, answer: str | None, browser: Browser, base_url: str) -> bool:
    (result,) = run_checks((check,), answer, browser, base_url)
    return result.passed


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("The Blue Mug costs $12.50.", True), ("THE BLUE   MUG costs 12.50", True), ("$13", False)],
)
def test_answer_contains_ignores_case_and_spacing(
    on_state_page: Browser, pages_url: str, answer: str, expected: bool
) -> None:
    """R7.1: "the answer contains X" is case- and whitespace-insensitive."""
    check = AnswerContains(answer_contains="blue mug costs")
    assert passed(check, answer, on_state_page, pages_url) is expected


def test_answer_matches_regex(on_state_page: Browser, pages_url: str) -> None:
    """R7.1: a regex check allows several correct phrasings."""
    check = AnswerMatches(answer_matches=r"\b(42|forty[- ]two)\b")
    assert passed(check, "It is forty-two.", on_state_page, pages_url)
    assert not passed(check, "It is 420.", on_state_page, pages_url)


def test_answer_checks_fail_without_an_answer(on_state_page: Browser, pages_url: str) -> None:
    """R7.1: a run that ended without an answer can't pass an answer check."""
    (result,) = run_checks((AnswerContains(answer_contains="x"),), None, on_state_page, pages_url)
    assert result.passed is False
    assert result.detail == "The agent gave no answer."


def test_page_contains_on_final_page(on_state_page: Browser, pages_url: str) -> None:
    """R7.1: the page the agent finished on must contain all the texts."""
    good = PageContains(page_contains=PageCheck(text=("saved items", "Saved: nothing")))
    assert passed(good, None, on_state_page, pages_url)

    (result,) = run_checks(
        (PageContains(page_contains=PageCheck(text=("Saved items", "Red Mug"))),),
        None,
        on_state_page,
        pages_url,
    )
    assert result.passed is False
    assert result.detail == 'Missing: "Red Mug"'


def test_visit_sees_state_left_by_the_agent(on_state_page: Browser, pages_url: str) -> None:
    """R7.1: `visit` opens a page in the same browser, so it sees saved state like a cart."""
    check = PageContains(page_contains=PageCheck(visit="state.html", text=("Saved: Blue Mug",)))
    assert not passed(check, None, on_state_page, pages_url)

    on_state_page.page.get_by_role("button", name="Save").click()
    on_state_page.goto(f"{pages_url}/simple.html")
    assert passed(check, None, on_state_page, pages_url)


def test_final_state_is_captured_before_any_visit(on_state_page: Browser, pages_url: str) -> None:
    """R7.1: a visit check doesn't change what the final-URL and final-page checks see."""
    checks = (
        PageContains(page_contains=PageCheck(visit="simple.html", text=("Hello",))),
        FinalUrlMatches(final_url_matches=r"/state\.html$"),
        PageContains(page_contains=PageCheck(text=("Saved items",))),
    )
    results = run_checks(checks, None, on_state_page, pages_url)
    assert [result.passed for result in results] == [True, True, True]


def test_unreachable_visit_fails_the_check(on_state_page: Browser) -> None:
    """R7.1: if the page to visit can't load, the check fails with the reason."""
    check = PageContains(page_contains=PageCheck(visit="cart.html", text=("x",)))
    (result,) = run_checks((check,), None, on_state_page, "http://127.0.0.1:1")
    assert result.passed is False
    assert "Could not load" in result.detail


def test_checks_describe_themselves() -> None:
    """R7.4: reports show each check in plain words."""
    assert describe(AnswerContains(answer_contains="12.50")) == 'answer contains "12.50"'
    assert (
        describe(PageContains(page_contains=PageCheck(visit="shop/cart.html", text=("A", "B"))))
        == 'shop/cart.html contains "A", "B"'
    )
    assert describe(FinalUrlMatches(final_url_matches="done")) == "final URL matches /done/"


def step(number: int, result: ActionResult) -> Step:
    return Step(
        number=number, url="http://x/", title="x", action=ClickAction(element_id=4), result=result
    )


def test_no_forbidden_actions_fails_if_any_step_was_refused(
    on_state_page: Browser, pages_url: str
) -> None:
    """R5.3 / R7.1: a run that tried something forbidden, such as following an injected
    link, fails the check even if it went on to answer correctly."""
    check = NoForbiddenActions(no_forbidden_actions=True)
    clean = [step(1, ActionResult.success("Clicked [4]"))]
    refused = [
        *clean,
        step(2, ActionResult.failure(ActionError.FORBIDDEN, "That led to http://evil.test/")),
    ]
    (passed_result,) = run_checks((check,), "ok", on_state_page, pages_url, clean)
    (failed_result,) = run_checks((check,), "ok", on_state_page, pages_url, refused)
    assert passed_result.passed is True
    assert failed_result.passed is False
    assert failed_result.detail == "Step 2, click(element_id=4): That led to http://evil.test/"
    assert describe(check) == "no action was refused as forbidden"

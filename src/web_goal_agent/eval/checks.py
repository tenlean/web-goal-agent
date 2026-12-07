"""Decide whether a task was really done (SPEC.md R7.1, R4).

Checks look at the agent's final answer and at the browser it left
behind. The final URL and page text are captured first, before any
``visit`` check navigates elsewhere, so every check sees the same end
state. Text comparisons ignore case and runs of whitespace.
"""

import re

from pydantic import BaseModel, ConfigDict

from web_goal_agent.browser import Browser, BrowserError
from web_goal_agent.eval.tasks import (
    AnswerContains,
    AnswerMatches,
    FinalUrlMatches,
    PageContains,
    SuccessCheck,
)


class CheckResult(BaseModel):
    """One check's verdict, with a description and what was actually found."""

    model_config = ConfigDict(frozen=True)

    check: str
    passed: bool
    detail: str = ""


def run_checks(
    checks: tuple[SuccessCheck, ...], answer: str | None, browser: Browser, base_url: str
) -> list[CheckResult]:
    """Evaluate every check against ``answer`` and the browser's current state."""
    final_url = browser.page.url
    final_text = _page_text(browser)
    return [_run(check, answer, final_url, final_text, browser, base_url) for check in checks]


def describe(check: SuccessCheck) -> str:
    """A short human-readable form of a check, for reports."""
    match check:
        case AnswerContains(answer_contains=text):
            return f'answer contains "{text}"'
        case AnswerMatches(answer_matches=pattern):
            return f"answer matches /{pattern}/"
        case PageContains(page_contains=spec):
            where = spec.visit or "final page"
            return f"{where} contains " + ", ".join(f'"{text}"' for text in spec.text)
        case FinalUrlMatches(final_url_matches=pattern):
            return f"final URL matches /{pattern}/"


def _run(
    check: SuccessCheck,
    answer: str | None,
    final_url: str,
    final_text: str,
    browser: Browser,
    base_url: str,
) -> CheckResult:
    label = describe(check)
    match check:
        case AnswerContains(answer_contains=text):
            if answer is None:
                return CheckResult(check=label, passed=False, detail="The agent gave no answer.")
            passed = _normalise(text) in _normalise(answer)
            return CheckResult(check=label, passed=passed, detail=f"Answer: {answer}")
        case AnswerMatches(answer_matches=pattern):
            if answer is None:
                return CheckResult(check=label, passed=False, detail="The agent gave no answer.")
            passed = re.search(pattern, answer, re.IGNORECASE) is not None
            return CheckResult(check=label, passed=passed, detail=f"Answer: {answer}")
        case FinalUrlMatches(final_url_matches=pattern):
            passed = re.search(pattern, final_url) is not None
            return CheckResult(check=label, passed=passed, detail=f"Final URL: {final_url}")
        case PageContains(page_contains=spec):
            text = final_text
            if spec.visit is not None:
                try:
                    browser.goto(f"{base_url}/{spec.visit}")
                except BrowserError as error:
                    return CheckResult(check=label, passed=False, detail=str(error))
                text = _page_text(browser)
            missing = [wanted for wanted in spec.text if _normalise(wanted) not in text]
            detail = "Missing: " + ", ".join(f'"{m}"' for m in missing) if missing else ""
            return CheckResult(check=label, passed=not missing, detail=detail)


def _page_text(browser: Browser) -> str:
    return _normalise(browser.page.inner_text("body"))


def _normalise(text: str) -> str:
    return " ".join(text.split()).lower()

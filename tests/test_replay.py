"""The HTML replay viewer (SPEC.md R6.2)."""

import io
import re
import time
from pathlib import Path

import pytest
from PIL import Image
from playwright.sync_api import Page

from tests.fakes import FakeChatModel, tool, verdict
from tests.test_outcomes import SCENARIOS, run_scenario
from web_goal_agent.actions.models import ElementBox
from web_goal_agent.agent.loop import Agent
from web_goal_agent.agent.models import Outcome
from web_goal_agent.agent.trace import (
    EvalRecord,
    TraceError,
    add_eval_record,
    load_trace,
    save_trace,
)
from web_goal_agent.browser import Browser
from web_goal_agent.config import AgentConfig
from web_goal_agent.eval.checks import CheckResult
from web_goal_agent.providers.base import ProviderError, ToolCall
from web_goal_agent.replay.viewer import (
    INDEX_FILE,
    REPLAY_FILE,
    build_replay,
    build_replays,
    failure_step,
    shrink_to_jpeg,
)

COUNT_BUTTON = 2  # on actions.html
DISABLED_BUTTON = 5


def record_run(
    browser: Browser,
    pages_url: str,
    run_dir: Path,
    replies: list[ToolCall | str | Exception],
    start: str = "actions.html",
) -> None:
    browser.new_session()
    model = FakeChatModel(replies=list(replies), reasoning="Thinking about <b>the page</b>.")
    Agent(browser, model, AgentConfig(), run_dir).run(
        "Click the count button", f"{pages_url}/{start}"
    )


def open_replay(browser: Browser, path: Path, step: int | None = None) -> Page:
    browser.new_session()
    page = browser.page
    page.goto(path.as_uri() + (f"#step-{step}" if step else ""))
    return page


THREE_STEPS: list[ToolCall | str | Exception] = [
    tool("click", element_id=COUNT_BUTTON),
    tool("click", element_id=DISABLED_BUTTON),
    tool("give_up", reason="The count never reaches 2."),
]


def test_replay_is_one_self_contained_file(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.2: screenshots, styles and script are all inside replay.html; nothing is fetched."""
    record_run(browser, pages_url, tmp_path, THREE_STEPS)
    path = build_replay(tmp_path)
    html = path.read_text()

    assert path == tmp_path / REPLAY_FILE
    assert html.count("data:image/png;base64,") == 3
    assert not re.search(r"""(src|href)=["']?(https?:|//)""", html)
    assert "<link" not in html
    assert "<script src" not in html


def test_viewer_steps_through_the_run(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R6.2: the viewer shows one step at a time, with buttons, keys and the timeline."""
    record_run(browser, pages_url, tmp_path, THREE_STEPS)
    page = open_replay(browser, build_replay(tmp_path))

    assert page.title() == "Replay: Click the count button"
    assert page.locator("#position").text_content() == "Step 1 of 3"
    assert page.locator("#action").text_content() == "click(element_id=2)"
    assert page.locator("#result").text_content() == "ok: Clicked [2]"
    assert page.locator("#reasoning").text_content() == "Thinking about <b>the page</b>."
    assert page.locator("#prev").is_disabled()
    assert page.locator("#screenshot").get_attribute("src", timeout=1000) is not None

    page.locator("#next").click()
    assert page.locator("#position").text_content() == "Step 2 of 3"
    assert page.locator("#result").text_content() == "not_interactable: Element [5] is disabled."
    assert page.url.endswith("#step-2")

    page.keyboard.press("ArrowRight")
    assert page.locator("#position").text_content() == "Step 3 of 3"
    assert page.locator("#next").is_disabled()

    page.locator("#timeline button", has_text="1").click()
    assert page.locator("#position").text_content() == "Step 1 of 3"


def test_acted_on_element_is_outlined_on_the_screenshot(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.2: the element a step clicked is outlined where it was in the screenshot."""
    record_run(browser, pages_url, tmp_path, THREE_STEPS)
    trace = load_trace(tmp_path)
    box = trace.steps[0].target_box
    assert box is not None
    page = open_replay(browser, build_replay(tmp_path))

    outline = page.locator("#target-box")
    assert outline.is_visible()
    width = trace.config.browser.viewport_width
    frame = page.locator("#shot-frame").bounding_box()
    drawn = outline.bounding_box()
    assert frame is not None and drawn is not None
    assert drawn["x"] - frame["x"] == pytest.approx(box.x / width * frame["width"], abs=1.5)

    page.keyboard.press("End")  # give_up has no element
    assert not outline.is_visible()


def test_element_outside_the_screenshot_is_not_outlined(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    record_run(browser, pages_url, tmp_path, THREE_STEPS)
    trace = load_trace(tmp_path)
    below = ElementBox(x=10, y=trace.config.browser.viewport_height + 50, width=40, height=20)
    first = trace.steps[0].model_copy(update={"target_box": below})
    save_trace(trace.model_copy(update={"steps": (first, *trace.steps[1:])}), tmp_path)

    page = open_replay(browser, build_replay(tmp_path))
    assert not page.locator("#target-box").is_visible()


def test_link_to_a_step_opens_that_step(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R6.2: replay.html#step-N opens on step N, so a step can be linked to."""
    record_run(browser, pages_url, tmp_path, THREE_STEPS)
    page = open_replay(browser, build_replay(tmp_path), step=2)
    assert page.locator("#position").text_content() == "Step 2 of 3"


def test_failure_step_is_highlighted(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R6.2: the step the run ended on is marked, and says why the run ended there."""
    record_run(browser, pages_url, tmp_path, THREE_STEPS)
    page = open_replay(browser, build_replay(tmp_path), step=3)

    chips = page.locator("#timeline button")
    assert chips.nth(2).get_attribute("class") == "failure"
    assert chips.nth(1).get_attribute("class") == "has-error"
    assert chips.nth(0).get_attribute("class") in ("", None)
    assert page.locator("#failure-banner").is_visible()
    assert page.locator("#failure-banner").text_content() == (
        "The run ended here: gave_up — The count never reaches 2."
    )
    assert page.locator("#outcome").text_content() == "gave_up"

    page.keyboard.press("ArrowLeft")
    assert not page.locator("#failure-banner").is_visible()


def test_successful_run_has_no_failure_step(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    record_run(
        browser, pages_url, tmp_path, [tool("finish", answer="Done"), verdict(True, "Shown.")]
    )
    assert failure_step(load_trace(tmp_path)) is None
    page = open_replay(browser, build_replay(tmp_path))
    assert page.locator("#timeline button.failure").count() == 0
    assert page.locator("#outcome-detail").text_content() == "Answer: Done"
    assert page.locator("#verdict").text_content() == "Passed: Shown."


def test_eval_verdict_and_checks_are_shown(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.2/R7.4: a false_success found by the eval's checks is what the viewer reports."""
    record_run(browser, pages_url, tmp_path, [tool("finish", answer="Done"), verdict(True)])
    add_eval_record(
        tmp_path,
        EvalRecord(
            task="count-twice",
            outcome=Outcome.FALSE_SUCCESS,
            reason='Success check failed: answer contains "2"',
            checks=(
                CheckResult(check='answer contains "2"', passed=False, detail="Answer: Done"),
                CheckResult(check="no action was refused as forbidden", passed=True),
            ),
        ),
    )
    assert failure_step(load_trace(tmp_path)) == 1
    page = open_replay(browser, build_replay(tmp_path))

    assert page.locator("#outcome").text_content() == "false_success"
    assert "The agent reported success" in (page.locator("#agent-outcome").text_content() or "")
    assert page.locator("#checks li").all_text_contents() == [
        '✗answer contains "2"(Answer: Done)',
        "✓no action was refused as forbidden",
    ]
    assert page.locator("#timeline button.failure").count() == 1


def test_crashed_run_can_be_replayed(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R6.2: an errored run shows the steps it took and the error."""
    with pytest.raises(ProviderError):
        record_run(
            browser,
            pages_url,
            tmp_path,
            [tool("click", element_id=COUNT_BUTTON), ProviderError("Ollama timed out")],
        )
    page = open_replay(browser, build_replay(tmp_path), step=2)
    assert page.locator("#outcome").text_content() == "errored"
    assert page.locator("#run-banner").text_content() == (
        "The run crashed during step 2: ProviderError: Ollama timed out"
    )
    # The step it crashed in is saved, so it's the one highlighted.
    assert page.locator("#timeline button.failure").all_text_contents() == ["2"]
    assert page.locator("#failure-banner").text_content() == (
        "The run crashed during this step: ProviderError: Ollama timed out"
    )


def test_run_that_crashed_in_its_first_step_says_so(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    with pytest.raises(ProviderError):
        record_run(browser, pages_url, tmp_path, [ProviderError("Ollama timed out")])
    page = open_replay(browser, build_replay(tmp_path))
    assert page.locator("#run-banner").text_content() == (
        "The run crashed during step 1: ProviderError: Ollama timed out"
    )
    assert page.locator("#timeline button.failure").all_text_contents() == ["1"]
    assert (page.locator("#failure-banner").text_content() or "").startswith(
        "The run crashed during this step:"
    )


def test_run_with_no_steps_can_be_replayed(browser: Browser, tmp_path: Path) -> None:
    """R6.2: a start page that never loaded still gets a viewer with the outcome."""
    browser.new_session()
    Agent(browser, FakeChatModel(replies=[]), AgentConfig(), tmp_path).run(
        "goal", "http://127.0.0.1:1/"
    )
    page = open_replay(browser, build_replay(tmp_path))
    assert page.locator("#outcome").text_content() == "navigation_error"
    assert page.locator("#no-steps").is_visible()
    assert not page.locator("#step").is_visible()


def test_page_text_is_shown_as_text_and_never_run(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.3/R6.2: HTML in a page's title or text can't break out of the viewer's data."""
    record_run(browser, pages_url, tmp_path, [tool("give_up", reason="x")], start="hostile.html")
    html = build_replay(tmp_path).read_text()
    assert html.count("</script>") == 2  # only the viewer's own two script elements

    page = open_replay(browser, tmp_path / REPLAY_FILE)
    page.locator("details:has(#snapshot) summary").click()
    assert page.evaluate("window.pwned") is None
    assert page.locator("#title").text_content() == (
        "</script><img src=x onerror=\"window.pwned='title'\">"
    )
    assert page.locator("#snapshot img").count() == 0
    assert "window.pwned='button'" in (page.locator("#snapshot").text_content() or "")


def test_eval_folder_gets_a_viewer_per_run_and_an_index(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.2: replay on an eval folder builds every task's viewer and links them."""
    record_run(browser, pages_url, tmp_path / "task-a", [tool("give_up", reason="x")])
    record_run(
        browser, pages_url, tmp_path / "task-b", [tool("finish", answer="ok"), verdict(True)]
    )
    (tmp_path / "results.json").write_text("{}")

    paths = build_replays(tmp_path)
    assert paths == [
        tmp_path / INDEX_FILE,
        tmp_path / "task-a" / REPLAY_FILE,
        tmp_path / "task-b" / REPLAY_FILE,
    ]
    browser.new_session()
    page = browser.page
    page.goto(paths[0].as_uri())
    assert page.locator("h1").text_content() == "1 of 2 runs succeeded"
    assert page.locator("tbody .badge").all_text_contents() == ["gave_up", "success"]
    page.locator("a", has_text="task-b").click()
    assert page.locator("#outcome").text_content() == "success"


def test_designed_to_fail_run_says_whether_it_failed_as_designed(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.2/R7.4: the viewer and the index show a designed-to-fail task's expected outcome."""
    for name, expected in (("fail-a", Outcome.GAVE_UP), ("fail-b", Outcome.STUCK_LOOP)):
        record_run(browser, pages_url, tmp_path / name, [tool("give_up", reason="Impossible")])
        add_eval_record(
            tmp_path / name,
            EvalRecord(task=name, outcome=Outcome.GAVE_UP, reason="Impossible", expected=expected),
        )
    (tmp_path / "results.json").write_text("{}")
    paths = build_replays(tmp_path)

    browser.new_session()
    page = browser.page
    page.goto(paths[0].as_uri())
    assert page.locator("h1").text_content() == ("1 of 2 designed to fail failed as designed")
    assert page.locator("tbody td:nth-child(3)").all_text_contents() == [
        "gave_up ✓",
        "stuck_loop ✗",
    ]
    page.goto(paths[1].as_uri())
    assert page.locator("#expected").text_content() == (
        "Designed to fail with gave_up: it failed as designed ✓"
    )
    page.goto(paths[2].as_uri())
    assert page.locator("#expected").text_content() == (
        "Designed to fail with stuck_loop, but it ended as gave_up ✗"
    )


def test_folder_without_a_trace_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "step-001.png").write_bytes(b"")
    with pytest.raises(TraceError, match="isn't a run, eval or comparison folder"):
        build_replays(tmp_path)


@pytest.mark.parametrize("outcome", list(Outcome), ids=str)
def test_every_outcome_can_be_replayed(
    outcome: Outcome, browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """M6 acceptance: `replay` builds a viewer for any run, whichever way it ended (R6.2)."""
    run_scenario(SCENARIOS[outcome], browser, pages_url, tmp_path)
    page = open_replay(browser, build_replay(tmp_path))

    assert page.locator("#outcome").text_content() == str(outcome)
    steps = load_trace(tmp_path).steps
    assert page.locator("#timeline button").count() == len(steps)
    failures = page.locator("#timeline button.failure")
    if outcome is Outcome.SUCCESS:
        assert failures.count() == 0
    else:
        assert failures.count() == 1
        assert failures.text_content() == str(steps[-1].number)


def test_replay_of_a_long_run_stays_quick_to_build(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    record_run(browser, pages_url, tmp_path, [tool("scroll", direction="down")] * 2 + THREE_STEPS)
    started = time.perf_counter()
    build_replay(tmp_path)
    assert time.perf_counter() - started < 2


def test_max_width_shrinks_screenshots_to_jpeg(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.2: a viewer to publish can have smaller screenshots; the outline still lines up."""
    record_run(browser, pages_url, tmp_path, THREE_STEPS)
    full_size = build_replay(tmp_path).stat().st_size
    path = build_replay(tmp_path, max_width=640)
    assert path.stat().st_size < full_size / 2

    page = open_replay(browser, path, step=1)
    image = page.locator("#screenshot")
    assert (image.get_attribute("src") or "").startswith("data:image/jpeg;base64,")
    assert page.evaluate("document.getElementById('screenshot').naturalWidth") == 640
    assert page.locator("#target-box").is_visible()


def test_shrinking_never_enlarges(tmp_path: Path) -> None:
    picture = tmp_path / "small.png"
    Image.new("RGB", (300, 200), "white").save(picture)
    with Image.open(io.BytesIO(shrink_to_jpeg(picture, 640))) as result:
        assert (result.format, result.size) == ("JPEG", (300, 200))
    with Image.open(io.BytesIO(shrink_to_jpeg(picture, 150))) as result:
        assert result.size == (150, 100)

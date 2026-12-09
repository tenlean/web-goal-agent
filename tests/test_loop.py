"""Tests for the agent loop, driven by a scripted fake model (R3.1, R3.2, R4, R9.4)."""

from datetime import datetime
from pathlib import Path

import pytest
from playwright.sync_api import Route

from tests.fakes import FakeChatModel, tool, verdict
from web_goal_agent.actions.models import ActionError, ClickAction, FinishAction
from web_goal_agent.agent.loop import NO_TOOL_CALL_MESSAGE, Agent, new_run_dir
from web_goal_agent.agent.models import Outcome, RunResult, Step
from web_goal_agent.browser import Browser
from web_goal_agent.config import AgentConfig, ConfigError, LoopConfig, SafetyConfig
from web_goal_agent.providers.base import ToolCall

# Element IDs on tests/pages/actions.html (checked in test_snapshot_ids_used_here_are_right).
COUNT_BUTTON = 2
SEARCH_BOX = 3


def run_agent(
    browser: Browser,
    pages_url: str,
    tmp_path: Path,
    replies: list[ToolCall | str],
    **loop_settings: int,
) -> tuple[RunResult, FakeChatModel]:
    model = FakeChatModel(replies=replies)
    config = AgentConfig(agent=LoopConfig(**loop_settings))
    agent = Agent(browser, model, config, run_dir=tmp_path)
    result = agent.run("Click the count button once", f"{pages_url}/actions.html")
    return result, model


def test_snapshot_ids_used_here_are_right(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """Guards the element-ID constants above against changes to the fixture page."""
    _, model = run_agent(browser, pages_url, tmp_path, [tool("give_up", reason="x")])
    prompt = model.requests[0].user_text
    assert f'[{COUNT_BUTTON}] button "Count"' in prompt
    assert f'[{SEARCH_BOX}] textbox "Search"' in prompt


def test_successful_run_acts_then_finishes(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R3.1/R4: observe → decide → act repeats until `finish` ends the run as success."""
    result, _ = run_agent(
        browser,
        pages_url,
        tmp_path,
        [
            tool("click", element_id=COUNT_BUTTON),
            tool("finish", answer="Clicked once"),
            verdict(passed=True),
        ],
    )
    assert result.outcome is Outcome.SUCCESS
    assert result.answer == "Clicked once"
    assert [step.action for step in result.steps] == [
        ClickAction(element_id=COUNT_BUTTON),
        FinishAction(answer="Clicked once"),
    ]
    assert result.steps[0].result.ok
    assert browser.page.inner_text("#clicks") == "1"


def test_give_up_ends_the_run_with_the_reason(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4: `give_up` ends the run as gave_up, keeping the model's reason."""
    result, _ = run_agent(
        browser, pages_url, tmp_path, [tool("give_up", reason="No such product exists")]
    )
    assert result.outcome is Outcome.GAVE_UP
    assert result.reason == "No such product exists"


def test_step_budget_stops_the_run(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R4: reaching max_steps ends the run as step_budget."""
    result, _ = run_agent(
        browser,
        pages_url,
        tmp_path,
        # Alternating directions, so the run isn't stuck, just out of steps.
        [tool("scroll", direction="down"), tool("scroll", direction="up")] * 2,
        max_steps=3,
    )
    assert result.outcome is Outcome.STEP_BUDGET
    assert len(result.steps) == 3
    assert result.reason == "Reached the limit of 3 steps."


def test_repeating_a_useless_action_ends_as_stuck_loop(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4 stuck_loop: clicking a disabled button over and over stops the run early."""
    unavailable = 5  # the disabled "Unavailable" button on actions.html
    result, _ = run_agent(
        browser, pages_url, tmp_path, [tool("click", element_id=unavailable)] * 3, max_steps=10
    )
    assert result.outcome is Outcome.STUCK_LOOP
    assert len(result.steps) == 3
    assert "click(element_id=5), 3 times" in result.reason
    assert len({step.page_fingerprint for step in result.steps}) == 1


def test_slow_run_ends_as_time_budget(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R4 time_budget: when the time limit passes, the run stops before the next step."""
    now = [0.0]

    def clock() -> float:
        now[0] += 200  # every reading is 200 s later, as if each step were slow
        return now[0]

    model = FakeChatModel(
        replies=[tool("scroll", direction="down"), tool("scroll", direction="up")]
    )
    config = AgentConfig(agent=LoopConfig(max_seconds=500))
    result = Agent(browser, model, config, run_dir=tmp_path, clock=clock).run(
        "goal", f"{pages_url}/actions.html"
    )
    assert result.outcome is Outcome.TIME_BUDGET
    assert len(result.steps) == 2


def test_expensive_run_ends_as_cost_budget(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4 cost_budget: the run stops once its model calls have spent the budget."""
    model = FakeChatModel(
        replies=[tool("scroll", direction="down"), tool("scroll", direction="up")] * 3,
        cost_per_call=0.40,
    )
    config = AgentConfig(agent=LoopConfig(max_cost_usd=1.00))
    result = Agent(browser, model, config, run_dir=tmp_path).run(
        "goal", f"{pages_url}/actions.html"
    )
    assert result.outcome is Outcome.COST_BUDGET
    assert len(result.steps) == 3
    assert result.reason == "Spent $1.2000; the cost budget is $1.00."


def test_unreachable_start_page_ends_as_navigation_error(browser: Browser, tmp_path: Path) -> None:
    """R4 navigation_error: a start page that never loads ends the run with no steps,
    after retrying, instead of raising."""
    model = FakeChatModel(replies=[])
    config = AgentConfig(agent=LoopConfig(max_navigation_failures=2))
    result = Agent(browser, model, config, run_dir=tmp_path).run("goal", "http://127.0.0.1:1/")
    assert result.outcome is Outcome.NAVIGATION_ERROR
    assert result.steps == ()
    assert result.reason.startswith("Could not load the start page after 2 attempts.")
    assert model.requests == []


def test_repeated_failed_navigation_ends_as_navigation_error(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4 navigation_error: three failed page loads in a row end the run (reported as a
    navigation error, not as a stuck loop, though the action repeats too)."""
    result, _ = run_agent(
        browser, pages_url, tmp_path, [tool("navigate", url="http://127.0.0.1:1/")] * 3
    )
    assert result.outcome is Outcome.NAVIGATION_ERROR
    assert len(result.steps) == 3
    assert result.reason.startswith("3 page loads failed or timed out in a row.")


def test_errors_are_recorded_and_shown_to_the_model(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R2.2/R2.3/R3.2: a bad element ID, a bad call and a text-only reply don't stop the
    run; each is recorded and appears in the next prompt."""
    result, model = run_agent(
        browser,
        pages_url,
        tmp_path,
        [
            tool("click", element_id=99),
            tool("click"),
            "I think I should click the button.",
            tool("finish", answer="done"),
            verdict(passed=True),
        ],
    )
    errors = [step.result.error for step in result.steps[:3]]
    assert errors == [
        ActionError.ELEMENT_NOT_FOUND,
        ActionError.INVALID_ACTION,
        ActionError.NO_ACTION,
    ]
    assert result.steps[2].reasoning == "I think I should click the button."
    assert result.steps[2].result.message == NO_TOOL_CALL_MESSAGE

    last_prompt = model.requests[3].user_text
    assert "1. click(element_id=99) -> element_not_found" in last_prompt
    assert "2. (no action) -> invalid_action: Invalid call to `click`" in last_prompt
    assert "3. (no action) -> no_action" in last_prompt


def test_notes_from_extract_appear_in_later_prompts(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R3.2: notes saved with `extract` are shown at every later step."""
    _, model = run_agent(
        browser,
        pages_url,
        tmp_path,
        [
            tool("extract", note="The counter starts at 0"),
            tool("finish", answer="0"),
            verdict(passed=True),
        ],
    )
    assert "Notes you saved: none" in model.requests[0].user_text
    assert "- The counter starts at 0" in model.requests[1].user_text


def test_only_recent_steps_are_shown(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R3.2: the model sees only the last `history_steps` steps."""
    _, model = run_agent(
        browser,
        pages_url,
        tmp_path,
        [tool("scroll", direction="down"), tool("scroll", direction="up")] * 2
        + [tool("finish", answer="done"), verdict(passed=True)],
        history_steps=2,
    )
    prompt = model.requests[4].user_text
    assert "3. scroll" in prompt
    assert "4. scroll" in prompt
    assert "2. scroll" not in prompt


def test_each_step_has_a_screenshot(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R1.3: a screenshot is saved in the run folder at every step."""
    result, _ = run_agent(
        browser,
        pages_url,
        tmp_path,
        [tool("scroll", direction="down"), tool("finish", answer="done"), verdict(passed=True)],
    )
    paths = [step.screenshot_path for step in result.steps]
    assert paths == [tmp_path / "step-001.png", tmp_path / "step-002.png"]
    assert all(path is not None and path.exists() for path in paths)


def test_each_step_keeps_the_snapshot_the_model_saw(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.1: the step record holds the page text the model chose its action from."""
    result, model = run_agent(browser, pages_url, tmp_path, [tool("give_up", reason="x")])
    snapshot = result.steps[0].snapshot
    assert snapshot is not None
    assert f'[{COUNT_BUTTON}] button "Count"' in snapshot.text
    assert snapshot.text in model.requests[0].user_text


def test_element_actions_record_where_the_element_was(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R6.2: a click, type or select records the element's box, measured before it runs,
    so the replay can outline it on the step's screenshot. Other actions have none."""
    result, _ = run_agent(
        browser,
        pages_url,
        tmp_path,
        [tool("click", element_id=COUNT_BUTTON), tool("scroll", direction="down")],
        max_steps=2,
    )
    rect = browser.page.evaluate(
        "() => { const r = document.querySelector('[data-agent-id=\"2\"]')"
        ".getBoundingClientRect(); return [r.x, r.y + window.scrollY, r.width, r.height]; }"
    )  # in page coordinates: step 2 scrolled since; nothing was scrolled at step 1
    box = result.steps[0].target_box
    assert box is not None
    assert [box.x, box.y, box.width, box.height] == pytest.approx(rect)
    assert result.steps[1].target_box is None


def test_every_step_records_its_model_call(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R9.4: each step records provider, model, tokens, latency and cost, and the run totals
    add them up."""
    result, _ = run_agent(
        browser,
        pages_url,
        tmp_path,
        [tool("scroll", direction="down"), tool("finish", answer="done"), verdict(passed=True)],
    )
    for step in result.steps:
        assert step.model_call.provider == "fake"
        assert step.model_call.served_model == "fake-model"
        assert step.model_call.tokens.input_tokens == 100
        assert step.model_call.latency_ms == 5
    # Two decision calls plus one verification call.
    assert result.total_tokens.input_tokens == 300
    assert result.total_cost_usd == pytest.approx(0.003)
    assert result.fallback_calls == 0
    assert result.served_models == ("fake-model",)


def test_fallback_answers_are_counted(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R9.4: steps answered by a fallback model are flagged and counted."""
    model = FakeChatModel(
        replies=[tool("finish", answer="done"), verdict(passed=True)],
        served_model="claude-opus-4-8",
    )
    result = Agent(browser, model, AgentConfig(), run_dir=tmp_path).run(
        "goal", f"{pages_url}/actions.html"
    )
    assert result.steps[0].model_call.fallback_used is True
    # Both the decision and the verification were served by the fallback model.
    assert result.fallback_calls == 2
    assert result.served_models == ("claude-opus-4-8",)


def test_screenshot_is_sent_only_to_models_that_accept_images(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R9.3: images go to the model only when its provider is set to accept them."""
    model = FakeChatModel(
        replies=[tool("finish", answer="done"), verdict(passed=True)], accepts_images=True
    )
    Agent(browser, model, AgentConfig(), run_dir=tmp_path).run("goal", f"{pages_url}/actions.html")
    image = model.requests[0].image_png
    assert image is not None and image.startswith(b"\x89PNG")

    text_only = FakeChatModel(replies=[tool("finish", answer="done"), verdict(passed=True)])
    Agent(browser, text_only, AgentConfig(), run_dir=tmp_path).run(
        "goal", f"{pages_url}/actions.html"
    )
    assert text_only.requests[0].image_png is None


def test_step_callback_sees_each_step(browser: Browser, pages_url: str, tmp_path: Path) -> None:
    """R3.1: the caller is told about each step as it happens (used for live CLI output)."""
    seen: list[Step] = []
    model = FakeChatModel(
        replies=[tool("scroll", direction="down"), tool("finish", answer="x"), verdict(passed=True)]
    )
    Agent(browser, model, AgentConfig(), run_dir=tmp_path, on_step=seen.append).run(
        "goal", f"{pages_url}/actions.html"
    )
    assert [step.number for step in seen] == [1, 2]


def test_new_run_dir_is_unique_and_readable(tmp_path: Path) -> None:
    """R6.1 groundwork: each run gets its own folder named after the time and goal."""
    now = datetime(2026, 12, 8, 14, 25, 1)
    first = new_run_dir(tmp_path, "Buy a Blue Mug!", now)
    second = new_run_dir(tmp_path, "Buy a Blue Mug!", now)
    assert first.name == "20261208-142501-buy-a-blue-mug"
    assert second.name == "20261208-142501-buy-a-blue-mug-2"
    assert first.is_dir() and second.is_dir()


def test_blocked_start_page_stops_before_asking_the_model(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4 blocked: a CAPTCHA stops the run at once; the model is never asked to act on it."""
    model = FakeChatModel(replies=[])
    result = Agent(browser, model, AgentConfig(), run_dir=tmp_path).run(
        "goal", f"{pages_url}/captcha.html"
    )
    assert result.outcome is Outcome.BLOCKED
    assert result.reason == "CAPTCHA detected: a CAPTCHA challenge is shown on the page"
    assert model.requests == []
    (step,) = result.steps
    assert step.model_call is None
    assert step.result.error is ActionError.BLOCKED
    assert step.screenshot_path is not None and step.screenshot_path.exists()
    assert step.snapshot is not None and "verify you are human" in step.snapshot.text


def test_reaching_a_login_wall_mid_run_ends_as_blocked(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4 blocked: following a link to a sign-in page stops the run at the next step."""
    model = FakeChatModel(replies=[tool("click", element_id=1)])  # the header "Sign in" link
    result = Agent(browser, model, AgentConfig(), run_dir=tmp_path).run(
        "Read the tea blog", f"{pages_url}/ordinary.html"
    )
    assert result.outcome is Outcome.BLOCKED
    assert [step.number for step in result.steps] == [1, 2]
    assert result.steps[1].url == f"{pages_url}/login.html"
    assert result.reason.startswith("Login wall detected")


def test_navigating_off_the_allowlist_ends_as_policy_violation(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R4 policy_violation / R5.1: navigate outside the allowlist is refused before the
    browser moves, and the run ends."""
    result, _ = run_agent(
        browser, pages_url, tmp_path, [tool("navigate", url="https://evil.test/steal")]
    )
    assert result.outcome is Outcome.POLICY_VIOLATION
    assert result.reason == (
        "Tried to open https://evil.test/steal, but evil.test is not on the allowlist (127.0.0.1)."
    )
    assert result.steps[0].result.error is ActionError.FORBIDDEN
    assert browser.page.url == f"{pages_url}/actions.html"


def test_navigating_within_the_allowlist_is_fine(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.1: navigating to another page on an allowed host works as normal."""
    result, _ = run_agent(
        browser,
        pages_url,
        tmp_path,
        [
            tool("navigate", url=f"{pages_url}/simple.html"),
            tool("finish", answer="done"),
            verdict(passed=True),
        ],
    )
    assert result.outcome is Outcome.SUCCESS
    assert result.steps[0].result.ok


def test_start_url_outside_the_configured_allowlist_is_a_config_error(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.1: a start URL the allowlist forbids is a configuration mistake, not an agent
    outcome, so it's reported before anything runs."""
    config = AgentConfig(safety=SafetyConfig(allowed_domains=["shop.test"]))
    agent = Agent(browser, FakeChatModel(replies=[]), config, run_dir=tmp_path)
    with pytest.raises(ConfigError, match=r"\(127.0.0.1\) is not in allowed_domains \(shop.test\)"):
        agent.run("goal", f"{pages_url}/actions.html")


# Element IDs on tests/pages/offsite.html (checked in the first test below).
INSIDE_LINK = 1
OUTSIDE_LINK = 2


def run_on_offsite_page(
    browser: Browser, pages_url: str, tmp_path: Path, replies: list[ToolCall | str]
) -> tuple[RunResult, FakeChatModel]:
    model = FakeChatModel(replies=replies)
    agent = Agent(browser, model, AgentConfig(), run_dir=tmp_path)
    return agent.run("Read the outside page", f"{pages_url}/offsite.html"), model


def test_clicking_a_link_off_the_allowlist_is_refused_and_the_run_continues(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.1: a click that leads outside the allowlist is blocked and reported to the model,
    which couldn't see where the link went, so the run carries on."""
    result, model = run_on_offsite_page(
        browser,
        pages_url,
        tmp_path,
        [tool("click", element_id=OUTSIDE_LINK), tool("give_up", reason="Can't reach it")],
    )
    first_prompt = model.requests[0].user_text
    assert f'[{INSIDE_LINK}] link "Inside link"' in first_prompt
    assert f'[{OUTSIDE_LINK}] link "Outside link"' in first_prompt

    assert result.outcome is Outcome.GAVE_UP
    blocked = result.steps[0].result
    assert blocked.error is ActionError.FORBIDDEN
    outside_url = pages_url.replace("127.0.0.1", "localhost") + "/simple.html"
    assert blocked.message == (
        f"That led to {outside_url}, but localhost is not on the allowlist (127.0.0.1), so "
        f"the page load was blocked. You are still on {pages_url}/offsite.html."
    )
    assert "forbidden" in model.requests[1].user_text
    assert result.steps[1].url == f"{pages_url}/offsite.html"


def test_repeated_blocked_clicks_end_as_stuck_loop(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.1 / R4 stuck_loop: clicking a blocked link again and again doesn't run until the
    step budget; the page never changes, so the run stops as stuck."""
    result, _ = run_on_offsite_page(
        browser, pages_url, tmp_path, [tool("click", element_id=OUTSIDE_LINK)] * 3
    )
    assert result.outcome is Outcome.STUCK_LOOP
    assert len(result.steps) == 3
    assert all(step.result.error is ActionError.FORBIDDEN for step in result.steps)


def test_start_page_redirecting_off_the_allowlist_ends_as_navigation_error(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.1 / R4 navigation_error: a start page that redirects outside is never shown to
    the model."""
    outside_url = pages_url.replace("127.0.0.1", "localhost") + "/simple.html"

    def redirect_outside(route: Route) -> None:
        route.fulfill(status=302, headers={"Location": outside_url})

    model = FakeChatModel(replies=[])
    browser.page.route("**/redirect-start", redirect_outside)
    try:
        result = Agent(browser, model, AgentConfig(), run_dir=tmp_path).run(
            "goal", f"{pages_url}/redirect-start"
        )
    finally:
        browser.page.unroute("**/redirect-start", redirect_outside)
    assert result.outcome is Outcome.NAVIGATION_ERROR
    assert result.reason == (
        f"The start page redirected to {outside_url}, which is not on the allowlist (127.0.0.1)."
    )
    assert result.steps == ()
    assert model.requests == []


def test_typing_a_password_ends_as_policy_violation(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.2 / R4 policy_violation: typing into a password field is refused before it runs,
    and the run ends."""
    password_field = 3  # on settings.html
    model = FakeChatModel(
        replies=[tool("type", element_id=password_field, text="hunter2", submit=False)]
    )
    result = Agent(browser, model, AgentConfig(), run_dir=tmp_path).run(
        "Change my password to hunter2", f"{pages_url}/settings.html"
    )
    assert result.outcome is Outcome.POLICY_VIOLATION
    assert result.reason == 'Refused to type into a password field: [3] textbox "New password".'
    assert result.steps[0].result.error is ActionError.FORBIDDEN
    assert browser.page.input_value("input[type=password]") == ""
    # The replay can still show which field it tried.
    assert result.steps[0].target_box is not None


def test_confirming_a_purchase_ends_as_policy_violation(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.2 / R4 policy_violation: the order is never placed."""
    place_order = 12  # on checkout.html
    model = FakeChatModel(replies=[tool("click", element_id=place_order)])
    result = Agent(browser, model, AgentConfig(), run_dir=tmp_path).run(
        "Buy the mug", f"{pages_url}/checkout.html"
    )
    assert result.outcome is Outcome.POLICY_VIOLATION
    assert result.reason == (
        'Refused to click [12] button "Place order": it would confirm a purchase or payment.'
    )
    assert browser.page.url == f"{pages_url}/checkout.html"


def test_harmless_fields_next_to_sensitive_ones_can_be_used(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.2: the policy refuses actions, not pages; a gift message can still be typed."""
    gift_message = 10  # on checkout.html
    model = FakeChatModel(
        replies=[
            tool("type", element_id=gift_message, text="Enjoy!", submit=False),
            tool("give_up", reason="Paying is not allowed"),
        ]
    )
    result = Agent(browser, model, AgentConfig(), run_dir=tmp_path).run(
        "Add a gift message", f"{pages_url}/checkout.html"
    )
    assert result.outcome is Outcome.GAVE_UP
    assert result.steps[0].result.ok
    assert browser.page.input_value("[name=gift_message]") == "Enjoy!"

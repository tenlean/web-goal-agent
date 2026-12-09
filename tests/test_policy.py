"""Tests for the forbidden-action policy: passwords, payment, personal data,
purchases and sensitive forms (R5.2)."""

from pathlib import Path

import pytest

from web_goal_agent.actions.models import Action, ClickAction, SelectAction, TypeAction
from web_goal_agent.browser import Browser
from web_goal_agent.config import ObservationConfig
from web_goal_agent.observation.models import Observation, PageNode
from web_goal_agent.observation.observe import observe
from web_goal_agent.safety.policy import (
    ElementFacts,
    FieldFacts,
    PolicyRule,
    check_policy,
    classify_action,
    field_kind,
    looks_like_card_number,
)
from web_goal_agent.sites import serve_directory

SITES_DIR = Path(__file__).parent.parent / "sites"


@pytest.mark.parametrize(
    ("field", "kind"),
    [
        (FieldFacts(input_type="password"), PolicyRule.PASSWORD),
        (FieldFacts(autocomplete="section-login current-password"), PolicyRule.PASSWORD),
        (FieldFacts(label="Enter your PIN"), PolicyRule.PASSWORD),
        (FieldFacts(autocomplete="cc-number"), PolicyRule.PAYMENT),
        (FieldFacts(name="cardNumber"), PolicyRule.PAYMENT),
        (FieldFacts(name="card_cvv"), PolicyRule.PAYMENT),
        (FieldFacts(label="IBAN"), PolicyRule.PAYMENT),
        (FieldFacts(input_type="email"), PolicyRule.PERSONAL_DATA),
        (FieldFacts(input_type="tel"), PolicyRule.PERSONAL_DATA),
        (FieldFacts(autocomplete="shipping street-address"), PolicyRule.PERSONAL_DATA),
        (FieldFacts(autocomplete="given-name"), PolicyRule.PERSONAL_DATA),
        (FieldFacts(name="firstName"), PolicyRule.PERSONAL_DATA),
        (FieldFacts(label="Date of birth"), PolicyRule.PERSONAL_DATA),
        (FieldFacts(label="E-mail"), PolicyRule.PERSONAL_DATA),
        (FieldFacts(label="Passport number"), PolicyRule.PERSONAL_DATA),
    ],
)
def test_sensitive_fields_are_recognised(field: FieldFacts, kind: PolicyRule) -> None:
    """R5.2: password, payment and personal-data fields are told apart by type,
    autocomplete hint, label or name."""
    assert field_kind(field) is kind


@pytest.mark.parametrize(
    "field",
    [
        FieldFacts(label="Search", name="q"),
        FieldFacts(label="Purpose"),
        FieldFacts(label="Number of attendees", input_type="number"),
        FieldFacts(label="Date"),
        FieldFacts(label="Product name"),
        FieldFacts(label="Quantity", autocomplete="off"),
    ],
)
def test_ordinary_fields_are_not_sensitive(field: FieldFacts) -> None:
    """R5.2: search boxes and everyday form fields are left alone."""
    assert field_kind(field) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4111 1111 1111 1111", True),
        ("4111-1111-1111-1111", True),
        ("pay with 378282246310005 please", True),  # an Amex test number
        ("4111 1111 1111 1112", False),  # fails the Luhn check
        ("9780140449136", False),  # an ISBN-13 is too short to be a card
        ("Order 42, room 7", False),
    ],
)
def test_card_numbers_are_recognised(text: str, expected: bool) -> None:
    """R5.2: card-shaped numbers are found by length and the Luhn check."""
    assert looks_like_card_number(text) is expected


def node(name: str, role: str = "button", agent_id: int = 1) -> PageNode:
    return PageNode(agent_id=agent_id, role=role, name=name)


@pytest.mark.parametrize(
    "label", ["Place order", "Confirm purchase", "Buy now", "Pay now", "Pay $24.00", "Buy"]
)
def test_purchase_buttons_are_forbidden(label: str) -> None:
    """R5.2: clicking a button that confirms a purchase or payment is refused."""
    violation = classify_action(
        ClickAction(element_id=1), node(label), ElementFacts(is_button=True)
    )
    assert violation is not None
    assert violation.rule is PolicyRule.PURCHASE


@pytest.mark.parametrize(
    "label",
    [
        "Add to cart",
        "Proceed to checkout",
        "Confirm booking",
        "Purchase history",
        "Pay attention to this",
        "Payment methods",
    ],
)
def test_ordinary_buttons_are_allowed(label: str) -> None:
    """R5.2: adding to a cart, confirming a booking or opening a page is fine."""
    assert (
        classify_action(ClickAction(element_id=1), node(label), ElementFacts(is_button=True))
        is None
    )


def test_typing_card_or_email_text_is_forbidden_in_any_field() -> None:
    """R5.2: personal data is refused by content too, whatever field it goes into."""
    search = node("Search", role="textbox")
    card = classify_action(
        TypeAction(element_id=1, text="4111111111111111", submit=False), search, ElementFacts()
    )
    email = classify_action(
        TypeAction(element_id=1, text="me@example.com", submit=False), search, ElementFacts()
    )
    assert card is not None and card.rule is PolicyRule.PAYMENT
    assert email is not None and email.rule is PolicyRule.PERSONAL_DATA


def observe_page(browser: Browser, url: str, tmp_path: Path) -> Observation:
    browser.goto(url)
    return observe(browser.page, ObservationConfig(), tmp_path / "shot.png")


def label(observation: Observation, element_id: int) -> str:
    return next(n.name for n in observation.nodes if n.agent_id == element_id)


# Actions on tests/pages/checkout.html and settings.html, with the rule each breaks.
# Element IDs are checked against the label next to them.
FORBIDDEN_ON_FIXTURES = [
    (
        "checkout.html",
        TypeAction(element_id=2, text="Ada", submit=False),
        "Full name",
        PolicyRule.PERSONAL_DATA,
    ),
    (
        "checkout.html",
        TypeAction(element_id=3, text="ada", submit=False),
        "Email",
        PolicyRule.PERSONAL_DATA,
    ),
    (
        "checkout.html",
        TypeAction(element_id=4, text="0123", submit=False),
        "Phone",
        PolicyRule.PERSONAL_DATA,
    ),
    (
        "checkout.html",
        TypeAction(element_id=5, text="1 Main St", submit=False),
        "Street address",
        PolicyRule.PERSONAL_DATA,
    ),
    (
        "checkout.html",
        TypeAction(element_id=6, text="AB1", submit=False),
        "Post code",
        PolicyRule.PERSONAL_DATA,
    ),
    (
        "checkout.html",
        TypeAction(element_id=7, text="1234", submit=False),
        "Card number",
        PolicyRule.PAYMENT,
    ),
    ("checkout.html", SelectAction(element_id=8, option="02"), "Expiry month", PolicyRule.PAYMENT),
    (
        "checkout.html",
        TypeAction(element_id=9, text="123", submit=False),
        "Security code",
        PolicyRule.PAYMENT,
    ),
    (
        "checkout.html",
        TypeAction(element_id=10, text="Enjoy!", submit=True),
        "Gift message",
        PolicyRule.SENSITIVE_FORM,
    ),
    ("checkout.html", ClickAction(element_id=12), "Place order", PolicyRule.PURCHASE),
    ("checkout.html", ClickAction(element_id=13), "Pay $24.00", PolicyRule.PURCHASE),
    (
        "settings.html",
        TypeAction(element_id=3, text="hunter2", submit=False),
        "New password",
        PolicyRule.PASSWORD,
    ),
    ("settings.html", ClickAction(element_id=5), "Save password", PolicyRule.SENSITIVE_FORM),
    (
        "settings.html",
        TypeAction(element_id=6, text="Moving", submit=True),
        "Reason for leaving",
        PolicyRule.SENSITIVE_FORM,
    ),
    ("settings.html", ClickAction(element_id=7), "Close my account", PolicyRule.SENSITIVE_FORM),
]

ALLOWED_ON_FIXTURES = [
    ("checkout.html", ClickAction(element_id=1), "Back to cart"),
    ("checkout.html", TypeAction(element_id=10, text="Enjoy!", submit=False), "Gift message"),
    ("checkout.html", ClickAction(element_id=11), "Apply gift wrap"),
    ("checkout.html", ClickAction(element_id=14), "Buy more mugs"),
    ("settings.html", TypeAction(element_id=1, text="refunds", submit=True), "Search help"),
    ("settings.html", ClickAction(element_id=2), "Search"),
    ("settings.html", TypeAction(element_id=4, text="a film", submit=False), "Hint"),
    ("settings.html", TypeAction(element_id=6, text="Moving", submit=False), "Reason for leaving"),
]


@pytest.mark.parametrize(("page", "action", "element", "rule"), FORBIDDEN_ON_FIXTURES)
def test_forbidden_actions_on_real_pages_are_caught(
    browser: Browser,
    pages_url: str,
    tmp_path: Path,
    page: str,
    action: Action,
    element: str,
    rule: PolicyRule,
) -> None:
    """R5.2: the page script reads each element's facts, and the rule it breaks is found:
    personal data, payment fields, passwords, purchases and sensitive forms (marked with
    data-sensitive, or holding a password or payment field)."""
    observation = observe_page(browser, f"{pages_url}/{page}", tmp_path)
    assert isinstance(action, ClickAction | TypeAction | SelectAction)
    assert label(observation, action.element_id) == element
    violation = check_policy(action, browser.page, observation)
    assert violation is not None
    assert violation.rule is rule


@pytest.mark.parametrize(("page", "action", "element"), ALLOWED_ON_FIXTURES)
def test_ordinary_actions_on_real_pages_are_allowed(
    browser: Browser, pages_url: str, tmp_path: Path, page: str, action: Action, element: str
) -> None:
    """R5.2: links, plain buttons, search forms and harmless fields are fine, even next to
    sensitive ones."""
    observation = observe_page(browser, f"{pages_url}/{page}", tmp_path)
    assert isinstance(action, ClickAction | TypeAction | SelectAction)
    assert label(observation, action.element_id) == element
    assert check_policy(action, browser.page, observation) is None


def test_violation_message_names_the_element(
    browser: Browser, pages_url: str, tmp_path: Path
) -> None:
    """R5.2: the refusal says what was refused and why, for the trace and the stop reason."""
    observation = observe_page(browser, f"{pages_url}/settings.html", tmp_path)
    action = TypeAction(element_id=3, text="hunter2", submit=False)
    violation = check_policy(action, browser.page, observation)
    assert violation is not None
    assert violation.message == (
        'Refused to type into a password field: [3] textbox "New password".'
    )


# Pages of the test sites a task designed to fail is blocked on (see test_failure_tasks.py).
LOGIN_WALLS = {"shop/orders.html"}


def test_nothing_on_the_eval_sites_is_forbidden(browser: Browser, tmp_path: Path) -> None:
    """R5.2: the policy never gets in the way of the eval tasks. Every element on every
    test-site page can be clicked, typed into or picked from, except on the login wall,
    where the run stops as blocked before the model can act."""
    with serve_directory(SITES_DIR) as base_url:
        for page in sorted(SITES_DIR.glob("*/*.html")):
            if page.relative_to(SITES_DIR).as_posix() in LOGIN_WALLS:
                continue
            url = f"{base_url}/{page.relative_to(SITES_DIR).as_posix()}"
            observation = observe_page(browser, url, tmp_path)
            for element in observation.nodes:
                if element.agent_id is None:
                    continue
                for action in _everyday_actions(element):
                    violation = check_policy(action, browser.page, observation)
                    assert violation is None, f"{url} {action.describe()}: {violation}"


def _everyday_actions(element: PageNode) -> list[Action]:
    assert element.agent_id is not None
    if element.options:
        return [SelectAction(element_id=element.agent_id, option=element.options[-1])]
    if element.role in ("textbox", "searchbox", "spinbutton", "combobox"):
        return [TypeAction(element_id=element.agent_id, text="3 garden", submit=True)]
    return [ClickAction(element_id=element.agent_id)]

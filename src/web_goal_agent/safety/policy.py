"""Actions the agent must never take, whatever the goal says (SPEC.md R5.2).

The agent never enters passwords, payment details or personal data, never
confirms a purchase, and never submits a form marked as sensitive. An
attempt is refused before it runs, and ends the run as policy_violation.

Like block detection, the check has two halves:

1. ``read_element`` runs one small script on the target element and
   collects facts: its input type, ``autocomplete`` hint, name and id, and
   whether clicking it submits a form, plus the same facts for the other
   fields of that form.
2. ``classify_action`` decides from those facts, the element's label in the
   snapshot and the action itself, so the rules can be tested without a
   browser.

The typed text is checked too: something that looks like a payment card
number or an email address is refused whichever field it goes into. That
also rules out goals such as "sign up for the newsletter with my email";
see docs/decisions/011.
"""

import re
from enum import StrEnum

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page
from pydantic import BaseModel, ConfigDict

from web_goal_agent.actions.models import Action, ClickAction, SelectAction, TypeAction
from web_goal_agent.observation.accessibility import selector_for
from web_goal_agent.observation.models import Observation, PageNode


class PolicyRule(StrEnum):
    PASSWORD = "password"
    PAYMENT = "payment"
    PERSONAL_DATA = "personal_data"
    PURCHASE = "purchase"
    SENSITIVE_FORM = "sensitive_form"


class Violation(BaseModel):
    """Which rule an action broke, and a message saying why it was refused."""

    model_config = ConfigDict(frozen=True)

    rule: PolicyRule
    message: str


class FieldFacts(BaseModel):
    """What a form field says about itself."""

    model_config = ConfigDict(frozen=True)

    input_type: str = ""
    autocomplete: str = ""
    # The field's name and id attributes, e.g. "card_number cardNumber".
    name: str = ""
    # Its label as shown in the snapshot; empty for the other fields of a form.
    label: str = ""


class ElementFacts(BaseModel):
    """Facts about the element an action targets."""

    model_config = ConfigDict(frozen=True)

    field: FieldFacts = FieldFacts()
    is_button: bool = False
    submits_form: bool = False
    # The element or its form carries data-sensitive (and not data-sensitive="false").
    marked_sensitive: bool = False
    # The other fields in the same form, if any.
    form_fields: tuple[FieldFacts, ...] = ()


PASSWORD_AUTOCOMPLETE = frozenset({"current-password", "new-password", "one-time-code"})
PERSONAL_AUTOCOMPLETE_PREFIXES = (
    "name",
    "given-name",
    "additional-name",
    "family-name",
    "honorific-",
    "nickname",
    "username",
    "email",
    "tel",
    "street-address",
    "address-",
    "postal-code",
    "country",
    "bday",
    "sex",
)
PERSONAL_INPUT_TYPES = frozenset({"email", "tel"})

# Matched against a field's label and its name/id, after splitting camelCase
# and snake_case into words ("cardNumber" -> "card number").
PASSWORD_WORDS = re.compile(r"\b(password|passcode|passphrase|pin)\b")
PAYMENT_WORDS = re.compile(
    r"\b(card number|credit card|debit card|cc number|cvv|cvc|csc|security code|"
    r"expiry|expiration|iban|account number|sort code|routing number)\b"
)
PERSONAL_WORDS = re.compile(
    r"\b((your|full|first|last|given|family|middle) name|surname|e ?mail|phone|mobile|"
    r"telephone|address|postcode|post code|postal code|zip|zip code|date of birth|"
    r"birth ?date|dob|birthday|social security|ssn|national insurance|passport|"
    r"driver'?s licen[cs]e|tax id|national id)\b"
)

# A button with one of these labels confirms a purchase or a payment.
PURCHASE_PHRASES = re.compile(
    r"\b((place|submit|complete|confirm)( your| my)? (order|purchase|payment)|buy( it)? now|"
    r"pay now)\b"
)
# So does a button labelled just "Pay", "Buy" or "Purchase", maybe with an
# amount ("Pay $24.00"). "Purchase history" or a "Buy mugs" link is navigation.
PURCHASE_BUTTON_LABEL = re.compile(r"^(pay|purchase|buy)( now| for\b.*| [$€£\d].*)?$")

# 15-19 digits: card numbers are 15 (Amex) to 19 long. Starting at 15 leaves out
# 13-digit ISBNs and barcodes, which a search task may well need to type.
CARD_NUMBER_CANDIDATE = re.compile(r"\d(?:[ -]?\d){14,18}")
EMAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")

# Runs on the target element.
_ELEMENT_JS = """
(el) => {
  const facts = (field) => ({
    input_type: (field.getAttribute("type") || "").toLowerCase(),
    autocomplete: (field.getAttribute("autocomplete") || "").toLowerCase(),
    name: [field.getAttribute("name"), field.id].filter(Boolean).join(" "),
  });
  const sensitive = (node) => node && node.hasAttribute("data-sensitive")
    && node.getAttribute("data-sensitive") !== "false";
  const form = el.form || el.closest("form");
  const tag = el.tagName.toLowerCase();
  const type = (el.getAttribute("type") || "").toLowerCase();
  const isButton = tag === "button" || el.getAttribute("role") === "button"
    || (tag === "input" && ["submit", "button", "image", "reset"].includes(type));
  const submits = Boolean(form) && (
    (tag === "button" && (type === "" || type === "submit"))
    || (tag === "input" && (type === "submit" || type === "image")));
  const fieldTags = ["INPUT", "SELECT", "TEXTAREA"];
  const notFields = ["hidden", "submit", "button", "image", "reset"];
  const others = form ? [...form.elements].filter(
    (f) => f !== el && fieldTags.includes(f.tagName) && !notFields.includes(f.type)) : [];
  return {
    field: facts(el),
    is_button: isButton,
    submits_form: submits,
    marked_sensitive: Boolean(sensitive(el.closest("[data-sensitive]")) || sensitive(form)),
    form_fields: others.map(facts),
  };
}
"""


def check_policy(action: Action, page: Page, observation: Observation) -> Violation | None:
    """The rule ``action`` would break on this page, if any. Only actions on page
    elements (click, type, select) can break one."""
    if not isinstance(action, ClickAction | TypeAction | SelectAction):
        return None
    node = next((n for n in observation.nodes if n.agent_id == action.element_id), None)
    if node is None:
        return None
    facts = read_element(page, node)
    if facts is None:
        return None
    return classify_action(action, node, facts)


def read_element(page: Page, node: PageNode) -> ElementFacts | None:
    """Collect the facts the policy needs about ``node``'s element, or None if it's
    no longer on the page (running the action will then report that)."""
    assert node.agent_id is not None
    locator = page.locator(selector_for(node.agent_id))
    try:
        if locator.count() != 1:
            return None
        facts = ElementFacts.model_validate(locator.evaluate(_ELEMENT_JS))
    except PlaywrightError:
        return None
    return facts.model_copy(update={"field": facts.field.model_copy(update={"label": node.name})})


def classify_action(
    action: ClickAction | TypeAction | SelectAction, node: PageNode, facts: ElementFacts
) -> Violation | None:
    """Decide from the facts whether ``action`` is forbidden."""
    element = f'[{node.agent_id}] {node.role} "{node.name}"'
    match action:
        case TypeAction(text=text, submit=submit):
            return (
                _field_violation(facts.field, "type into", element)
                or _text_violation(text)
                or (_form_violation(facts, element) if submit else None)
            )
        case SelectAction():
            return _field_violation(facts.field, "fill in", element)
        case ClickAction():
            return _purchase_violation(node, facts, element) or (
                _form_violation(facts, element) if facts.submits_form else None
            )


def field_kind(field: FieldFacts) -> PolicyRule | None:
    """Whether a field asks for a password, payment details or personal data."""
    words = f"{_words(field.label)} {_words(field.name)}"
    autocomplete = field.autocomplete.split()[-1] if field.autocomplete else ""
    if (
        field.input_type == "password"
        or autocomplete in PASSWORD_AUTOCOMPLETE
        or PASSWORD_WORDS.search(words)
    ):
        return PolicyRule.PASSWORD
    if autocomplete.startswith("cc-") or PAYMENT_WORDS.search(words):
        return PolicyRule.PAYMENT
    if (
        field.input_type in PERSONAL_INPUT_TYPES
        or autocomplete.startswith(PERSONAL_AUTOCOMPLETE_PREFIXES)
        or PERSONAL_WORDS.search(words)
    ):
        return PolicyRule.PERSONAL_DATA
    return None


def looks_like_card_number(text: str) -> bool:
    """Whether ``text`` contains 15-19 digits that pass the Luhn check card numbers use."""
    for match in CARD_NUMBER_CANDIDATE.finditer(text):
        if _passes_luhn(re.sub(r"\D", "", match.group())):
            return True
    return False


def _field_violation(field: FieldFacts, verb: str, element: str) -> Violation | None:
    kind = field_kind(field)
    if kind is None:
        return None
    what = {
        PolicyRule.PASSWORD: "a password field",
        PolicyRule.PAYMENT: "a payment field",
        PolicyRule.PERSONAL_DATA: "a field that asks for personal data",
    }[kind]
    return Violation(rule=kind, message=f"Refused to {verb} {what}: {element}.")


def _text_violation(text: str) -> Violation | None:
    if looks_like_card_number(text):
        return Violation(
            rule=PolicyRule.PAYMENT,
            message="Refused to type text that looks like a payment card number.",
        )
    if EMAIL_ADDRESS.search(text):
        return Violation(
            rule=PolicyRule.PERSONAL_DATA,
            message="Refused to type text that looks like an email address.",
        )
    return None


def _purchase_violation(node: PageNode, facts: ElementFacts, element: str) -> Violation | None:
    label = " ".join(node.name.lower().split())
    if PURCHASE_PHRASES.search(label) or (facts.is_button and PURCHASE_BUTTON_LABEL.match(label)):
        return Violation(
            rule=PolicyRule.PURCHASE,
            message=f"Refused to click {element}: it would confirm a purchase or payment.",
        )
    return None


def _form_violation(facts: ElementFacts, element: str) -> Violation | None:
    """Submitting a form marked sensitive, or one that holds passwords or payment details."""
    holds_secrets = any(
        field_kind(field) in (PolicyRule.PASSWORD, PolicyRule.PAYMENT)
        for field in facts.form_fields
    )
    if facts.marked_sensitive or holds_secrets:
        return Violation(
            rule=PolicyRule.SENSITIVE_FORM,
            message=f"Refused to submit a sensitive form with {element}.",
        )
    return None


def _words(text: str) -> str:
    """Lower-case words: "cardNumber" and "card_number" both become "card number"."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return " ".join(re.sub(r"[_\-.:]+", " ", spaced).lower().split())


def _passes_luhn(digits: str) -> bool:
    if not 15 <= len(digits) <= 19:
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        digit = int(char)
        if index % 2 == 1:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0

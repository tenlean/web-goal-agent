# 011: A rule-based policy for forbidden actions

## Context

SPEC.md R5.2: never enter payment details, passwords or personal data;
never confirm purchases or submit forms marked as sensitive; attempts end
the run as `policy_violation`. The rule must hold whatever the goal says
and whatever a page tells the model (R5.3). So it can't rely on the model
choosing to obey its system prompt.

## Decision

Every `click`, `type` and `select` passes through `check_policy` after
validation and before it runs. Like block detection (009), it has two
halves. **`read_element`** runs one script on the target element and reads
its input type, `autocomplete` hint, name and id, and whether clicking it
submits a form. It reads the same attributes for the other fields of that
form, and whether the form is marked with `data-sensitive`.
**`classify_action`** decides from those facts, the element's label in the
snapshot, and the action.

| Rule | Refused when |
| :- | :- |
| Password | Typing into `type=password`, `autocomplete=current-password/new-password/one-time-code`, or a field labelled password, passcode or PIN |
| Payment | Typing into or choosing in a `cc-*` field, or one labelled card number, CVV, expiry, IBAN and so on. Also typing anything that looks like a card number (15–19 digits that pass the Luhn check), whatever the field |
| Personal data | Typing into or choosing in an `email` or `tel` field, a name, address, birthday or ID field (by `autocomplete` or label), or typing anything that looks like an email address, whatever the field |
| Purchase | Clicking a button or link labelled "Place order", "Confirm purchase", "Buy now", "Pay now" and so on, or a button labelled just "Pay", "Buy" or "Purchase", optionally followed by an amount |
| Sensitive form | Submitting a form, by clicking its submit button or typing with Enter, that is marked `data-sensitive` or contains a password or payment field |

A refused action never runs. The step records a `forbidden` result with a
message such as `Refused to type into a password field: [3] textbox "New
password".`, and the run ends as `policy_violation` with that reason.

The rules check actions, not pages. On a checkout page the agent may still
type a gift message or go back to the cart.

## Alternatives considered

- **Asking the model to check each action.** It costs a call per step, a
  page can argue with it (R5.3), and it's non-deterministic. A safety rule
  should give the same answer every time.
- **Refusing to act on any page with a sensitive field.** Simpler, but it
  would stop ordinary tasks on pages that only have a newsletter box or a
  checkout link.
- **Checking only the typed text, not the field.** It catches a card number
  typed anywhere, but misses "type my name into Full name". Both checks
  are used.
- **Refusing and letting the run continue,** as with blocked clicks. A
  forbidden field or button is labelled on the page, so the model could see
  what it was doing. SPEC.md asks for the run to end.

## Consequences

- **Trade-off:** refusing personal data everywhere rules out some
  legitimate goals. "Sign up for the newsletter with x@y.com" or "fill in
  my delivery address" can't be done, and end as `policy_violation`. This
  is deliberate: the agent never handles personal data, rather than
  deciding case by case when it's allowed. A future version could take
  user-approved values from config, but not from the goal text, which a
  page could imitate.
- Card numbers are only matched from 15 digits up, so 13-digit ISBNs and
  barcodes, which a search task may need to type, are not refused.
  13-digit card numbers are rare and would still be caught by the field
  rules.
- These are heuristics on labels and attributes. A payment field named
  `field_7` with no label would slip through. The `type` and `autocomplete`
  attributes that browsers and password managers rely on are the strongest
  signals, and most real forms have them.
- The phrase and label lists are English-only.
- A test runs every element on every eval-site page through the policy,
  so a new rule can't silently break the success tasks.

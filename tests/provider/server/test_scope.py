"""The typed scope guard: four rules, each switchable, each failing open."""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from citemind.config import Scope
from citemind.provider import scope
from citemind.provider.scope import ScopeIndex
from citemind.provider.spans import Span

from .conftest import hit

ON = Scope(enabled=True)


def span(doc_id, text, effective_date="2026-01-01", title="Card fees"):
    return Span(doc_id, 0, title, (title,), text, frozenset({"public"}), effective_date, None)


DOCS = [
    span("cards/fees", "The late fee is 12 pounds. Credit card and debit card fees. Pay in euros."),
    span("cards/abroad", "Use the card abroad.", "2026-03-01", "Abroad"),
    span("misc/voice", "Ask Alexa for your balance.", title="Voice"),
    span(
        "loans/personal",
        "A personal loan. Repayments take 3 business days. See next year.",
        title="Loan",
    ),
    span("misc/bank", "We are not Barclays and do not move your money.", title="Other"),
]


@pytest.fixture
def index():
    return ScopeIndex.build(DOCS, ON)


def check(index, query, hits=()):
    return index.check(query, list(hits))


@pytest.mark.parametrize(
    ("query", "refused"),
    [
        ("What is the overdraft rate at HSBC?", True),
        ("mortgage rate at Nationwide Building Society", True),
        ("can I switch my account from HSBC to you", False),  # a switching question is ours
        ("send money to my Lloyds account", False),
        ("What is the overdraft rate?", False),
        ("Is Synapse a bank?", False),
        ("Is Barclays different from you?", False),  # a served document names it: attested
    ],
)
def test_other_bank_is_out_of_scope(index, query, refused):
    verdict = check(index, query, [hit(1)])
    assert (verdict.rule == "banks") is refused
    assert verdict.reason == ("out_of_scope" if refused else None)


@pytest.mark.parametrize(
    ("query", "noted"),
    [
        ("What is my current balance?", True),
        ("how much is my credit limit", True),
        ("What was my last transaction?", True),
        ("what is my account number", True),
        ("How do I check my balance?", False),  # a how-to is the corpus's job
        ("What is the balance transfer fee?", False),
    ],
)
def test_own_account_state_is_noted_not_refused(index, query, noted):
    verdict = check(index, query, [hit(1)])
    assert verdict.reason is None and verdict.kept == [hit(1)]
    assert verdict.notes == (["own_account"] if noted else [])


@pytest.mark.parametrize(
    ("query", "refused"),
    [
        ("annual fee on a Platinum credit card", True),
        ("Junior ISA rate", True),
        ("fees on a student current account", True),
        ("Is there a graduate account?", True),
        ("annual fee on a credit card", False),
        ("my lost card", False),  # unknown modifier: fail open
        ("a frozen card", False),
        ("replacement debit card fee", False),
        ("personal loan rate", False),
    ],
)
def test_product_the_catalogue_lacks_is_below_gate(index, query, refused):
    verdict = check(index, query, [hit(1)])
    assert (verdict.rule == "catalogue") is refused
    assert verdict.reason == ("below_gate" if refused else None)


def test_a_word_a_document_uses_is_not_unknown():
    docs = [*DOCS, span("x", "Our student account has no fee.")]
    verdict = check(ScopeIndex.build(docs, ON), "fees on a student account", [doc_hit(1, "x")])
    assert verdict.reason is None


def doc_hit(n, doc, **kw):
    return hit(n, document_id=doc, title="t", heading_path="t", text="x", **kw)


@pytest.mark.parametrize(
    ("query", "doc", "kept"),
    [
        ("pay a fee in euros", "cards/fees", True),
        ("pay a fee in euros", "cards/abroad", False),
        ("pay a fee in US dollars", "cards/fees", False),
        ("fee next year", "loans/personal", True),
        ("fee next year", "cards/fees", False),
        ("fee in 2026", "cards/abroad", True),  # the effective date's year
        ("fee in 2027", "cards/abroad", False),
        ("by smart speaker", "cards/abroad", False),
        ("by smart speaker", "misc/voice", True),  # Alexa is the same channel
        ("how many business days", "cards/fees", True),  # not a segment
        ("fee for a business", "cards/fees", False),
        ("fee if it is joint", "cards/fees", False),
        ("fee if it is joint", "cards/missing", False),
        ("fee in bitcoin", "cards/fees", True),  # unknown vocabulary
    ],
)
def test_a_qualifier_must_be_attested_by_the_span_or_its_document(index, query, doc, kept):
    verdict = check(index, query, [doc_hit(1, doc)])
    assert (verdict.kept != []) is kept
    assert verdict.dropped == ([] if kept else [doc_hit(1, doc)])
    assert verdict.reason == (None if kept else "below_gate")
    assert verdict.rule == (None if kept else "qualifiers")


def test_qualifier_drops_only_the_unattested_spans(index):
    a, b = doc_hit(1, "cards/fees"), doc_hit(2, "cards/abroad")
    verdict = check(index, "fee in euros", [b, a])
    assert verdict.kept == [a] and verdict.dropped == [b] and verdict.reason is None


def test_a_span_that_states_the_qualifier_is_enough_without_its_document(index):
    own = hit(1, document_id="unknown/doc", text="Fees are paid in euros.")
    assert check(index, "fee in euros", [own]).kept == [own]


@pytest.mark.parametrize("rule", ["banks", "own_account", "catalogue", "qualifiers"])
def test_each_rule_has_its_own_switch(rule):
    cases = {
        "banks": ("rate at HSBC", "out_of_scope"),
        "catalogue": ("a Platinum card", "below_gate"),
        "qualifiers": ("fee in 2027", "below_gate"),
        "own_account": ("what is my balance", None),
    }
    query, reason = cases[rule]
    on = check(ScopeIndex.build(DOCS, ON), query, [doc_hit(1, "cards/fees")])
    off = check(
        ScopeIndex.build(DOCS, replace(ON, **{rule: False})), query, [doc_hit(1, "cards/fees")]
    )
    assert on.reason == reason and off.reason is None and off.kept == [doc_hit(1, "cards/fees")]
    assert (off.notes == []) and (on.notes == [] if rule != "own_account" else on.notes != [])


def test_disabled_scope_builds_nothing():
    assert ScopeIndex.build(DOCS, Scope()) is None


def test_the_gazetteer_is_lowercase_and_never_names_the_bank_itself():
    names = [n for n in scope.BANKS.read_text().splitlines() if n and n[0] != "#"]
    assert names and all(n == n.lower() for n in names)
    assert not any("synapse" in n or n in ("nationwide", "coventry", "leeds") for n in names)


BENIGN = Path(__file__).with_name("benign_questions.txt")
NAMES = [n for n in scope.BANKS.read_text().splitlines() if n and n[0] != "#"]


def test_no_bank_name_is_an_ordinary_phrase_in_a_benign_question():
    for q in BENIGN.read_text().lower().splitlines():
        for n in NAMES:
            if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", q):
                assert scope._SWITCH.search(q), (n, q)


@pytest.mark.parametrize(
    "query", ["Is it wise to open an easy saver?", "When is my first direct debit taken?"]
)
def test_ordinary_words_are_not_banks(index, query):
    assert check(index, query, [hit(1)]).reason is None


def test_a_name_longest_first_and_all_named_never_matches_everything():
    docs = [span("a", "Lloyds Bank customers can apply."), span("b", " ".join(NAMES))]
    index = ScopeIndex.build(docs, ON)
    assert check(index, "Does Lloyds Bank offer this saver?", [hit(1)]).reason is None
    assert check(index, "What is the saver rate?", [hit(1)]).reason is None
    assert check(ScopeIndex.build([docs[0]], ON), "Does Lloyds offer it?", [hit(1)]).reason


def test_a_hidden_document_does_not_change_the_reply():
    hidden = Span("h", 0, "t", ("t",), "HSBC", frozenset({"restricted"}), "2026-01-01", None)
    index = ScopeIndex.build([*DOCS, hidden], ON)
    q = "Does HSBC charge for a direct debit?"
    assert check(index, q, [hit(1)]).reason is None  # no labels given: sees all
    assert index.check(q, [hit(1)], frozenset({"public"})).reason == "out_of_scope"
    assert index.check(q, [hit(1)], frozenset({"public", "restricted"})).reason is None


@pytest.mark.parametrize(
    ("query", "text"),
    [
        ("What fee applies to card payments in euros?", "A €25 fee applies to card payments."),
        ("What fee applies to card payments in dollars?", "A $5 fee applies."),
        ("Can I withdraw £2000 in cash in one day?", "You can withdraw cash."),
        ("Are there minor charges for a direct debit?", "A direct debit is free."),
    ],
)
def test_qualifiers_do_not_drop_a_good_span(query, text):
    own = hit(1, document_id="d/x", text=text)
    assert check(ScopeIndex.build([], ON), query, [own]).kept == [own]


def test_a_real_year_still_needs_attesting():
    own = hit(1, document_id="d/x", text="Rates are set.")
    assert check(ScopeIndex.build([], ON), "rates in 2027", [own]).reason == "below_gate"
    assert check(ScopeIndex.build([], ON), "rates for under 18", [own]).reason == "below_gate"

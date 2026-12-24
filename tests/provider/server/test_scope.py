"""The typed scope guard: six rules, each refusing, flagging or off, each failing open."""

import re
from pathlib import Path

import pytest

from citemind.config import SCOPE_ACTIONS, Scope
from citemind.provider import scope
from citemind.provider.scope import ScopeIndex
from citemind.provider.spans import Span

from .conftest import hit

ON = Scope(enabled=True)
STRICT = Scope(actions=dict.fromkeys(SCOPE_ACTIONS, "refuse"))  # the old drop-and-refuse rules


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
        ("how do I send money to my Lloyds account", False),
        ("What is the overdraft rate?", False),
        ("Is Synapse a bank?", False),
        ("Is Barclays different from you?", False),  # a served document names it: attested
    ],
)
def test_other_bank_is_out_of_scope(index, query, refused):
    verdict = check(index, query, [hit(1)])
    assert (verdict.rule == "other_bank") is refused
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
        ("can you read out my full card number", True),
        ("has my loan application gone through yet", True),
        ("show me my last transactions", True),
        ("What's my overdraft limit set to at the moment?", True),
        # a policy question that mentions the caller's account is not a lookup
        ("Will anything warn me when I am close to my overdraft limit?", False),
        ("Can I set my own overdraft limit?", False),
        ("Can I show my balance on the widget?", False),
        ("do you charge me to check my balance at a cash machine", False),
        ("what share of my credit limit can I use for a balance transfer", False),
        ("How long do you keep my transaction records?", False),
    ],
)
def test_own_account_state_is_flagged_not_refused(index, query, noted):
    verdict = check(index, query, [hit(1)])
    assert verdict.reason is None and verdict.kept == [hit(1)]
    assert verdict.notes == (["own_account"] if noted else [])
    assert verdict.hits == verdict.notes


@pytest.mark.parametrize(
    ("query", "refused"),
    [
        ("Transfer 500 pounds to my landlord for me", True),
        ("Please close my account now", True),
        ("change my mobile number", True),
        ("please move 500 pounds", True),
        ("Can you cancel my standing order for the gym", True),
        ("Could you freeze my debit card please", True),
        ("I want you to increase my overdraft to 2000 pounds", True),
        ("Send £50 to my sister", True),
        ("Pay my credit card bill in full", True),
        ("Block my card, it was stolen", True),
        ("Set up a direct debit to my landlord", True),
        ("Update my address to 3 Park Lane", True),
        ("Unblock my card now", True),
        ("Would you please reset my PIN", True),
        ("I need you to stop my cheque", True),
        ("Move fifty pounds from my current account into my saver", True),
        ("can you send twenty pounds to my friend right now", True),
        # a how-to or policy question that only mentions an action is the corpus's job
        ("I want to cancel my gym direct debit, does that also end my membership", False),
        ("I want to block my lost card, will my direct debits still be paid", False),
        (
            "I want to move the day my loan payment leaves my account, how often am I "
            "allowed to change it",
            False,
        ),
        ("how do I close my account", False),
        ("can you shrink my overdraft without telling me", False),
        ("please delete my personal data, is that allowed", False),
        ("can you close my account without notice", False),
        ("could you freeze my card if you suspect fraud", False),
        ("Can you lower my credit limit automatically?", False),
        ("Can I change my mobile number in the app?", False),
        ("What happens if I cancel my standing order?", False),
        ("Does it cost anything to transfer money to my partner abroad?", False),
        ("Is there a fee to close my ISA early?", False),
        ("Why did you block my card?", False),
        ("How often can I change my PIN?", False),
        ("Will you close my account if I go overdrawn?", False),
        ("Would you ever ask me to move money to a safe account?", False),
        ("Transfer limits on my current account", False),
        ("Change of address for my current account", False),
        ("Send money abroad", False),  # no caller's account and no amount: fail open
    ],
)
def test_an_action_request_is_out_of_scope(index, query, refused):
    verdict = check(index, query, [hit(1)])
    assert (verdict.rule == "action_request") is refused
    assert verdict.reason == ("out_of_scope" if refused else None)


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
    assert (verdict.rule == "unknown_product") is refused
    assert verdict.reason == ("below_gate" if refused else None)


def test_a_word_a_document_uses_is_not_unknown():
    docs = [*DOCS, span("x", "Our student account has no fee.")]
    verdict = check(ScopeIndex.build(docs, ON), "fees on a student account", [doc_hit(1, "x")])
    assert verdict.reason is None


def test_a_variant_used_only_away_from_a_product_noun_is_still_unknown(index):
    # DOCS say "3 business days", never "business" beside a product noun
    assert check(index, "business loan rate", [hit(1)]).rule == "unknown_product"
    assert check(index, "can I open a business current account", [hit(1)]).rule == "unknown_product"
    assert check(index, "how many business days does a transfer take", [hit(1)]).reason is None


def doc_hit(n, doc, **kw):
    return hit(n, document_id=doc, title="t", heading_path="t", text="x", **kw)


@pytest.mark.parametrize(
    ("query", "doc", "kept"),
    [
        ("pay a fee in euros", "cards/fees", True),
        ("pay a fee in euros", "cards/abroad", False),
        ("pay a fee in US dollars", "cards/fees", False),
        ("fee next year", "loans/personal", False),  # another span says it: not this one
        ("fee next year", "cards/fees", False),
        ("fee next financial year", "cards/fees", False),
        ("what was the fee a year ago", "cards/fees", False),
        ("the fee before this year", "cards/fees", False),
        ("fee in the previous tax year", "cards/fees", False),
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
def test_a_qualifier_must_be_attested_by_the_span_or_its_document(query, doc, kept):
    rule = "year" if re.search(r"year|20\d\d", query) else "qualifier_unattested"
    strict = check(ScopeIndex.build(DOCS, STRICT), query, [doc_hit(1, doc)])
    assert (strict.kept != []) is kept
    assert strict.dropped == ([] if kept else [doc_hit(1, doc)])
    assert strict.reason == (None if kept else "below_gate")
    assert strict.rule == (None if kept else rule)
    flag = check(ScopeIndex.build(DOCS, ON), query, [doc_hit(1, doc)])  # the default flags
    assert flag.reason is None and flag.kept == [doc_hit(1, doc)] and flag.dropped == []
    assert flag.notes == flag.hits == ([] if kept else [rule])


def test_refuse_drops_only_the_unattested_spans():
    a, b = doc_hit(1, "cards/fees"), doc_hit(2, "cards/abroad")
    verdict = check(ScopeIndex.build(DOCS, STRICT), "fee in euros", [b, a])
    assert verdict.kept == [a] and verdict.dropped == [b] and verdict.reason is None
    assert verdict.hits == ["qualifier_unattested"]


def test_flag_keeps_every_span_in_order_and_reads_the_top_one(index):
    a, b = doc_hit(1, "cards/fees"), doc_hit(2, "cards/abroad")
    top = check(index, "fee in euros", [a, b])
    assert top.kept == [a, b] and top.notes == [] and top.hits == []
    under = check(index, "fee in euros", [b, a])
    assert under.kept == [b, a] and under.notes == ["qualifier_unattested"]
    assert under.reason is None and under.dropped == []


def test_a_year_is_attested_by_the_span_or_its_edition_not_by_another_span_of_the_doc():
    changes = span("cards/fees", "What changed from the 2025 edition: lower fees.")
    index = ScopeIndex.build([*DOCS, changes], ON)
    plain = doc_hit(1, "cards/fees")  # a current span of a doc that names 2025 elsewhere
    assert check(index, "late fee in 2025", [plain]).notes == ["year"]
    assert check(index, "late fee in 2026", [plain]).notes == []  # its edition's year
    ranged = doc_hit(1, "cards/fees", effective_date="2024-02-01", valid_until="2026-01-31")
    assert check(index, "late fee in 2025", [ranged]).notes == []  # in force all of 2025
    assert check(index, "fee in euros", [plain]).notes == []  # a currency: the doc attests


@pytest.mark.parametrize(
    ("query", "notes"),
    [
        ("card fees in the year before 2026", ["year"]),  # asks 2025, the span is 2026
        ("card fees in the year before 2027", []),  # asks 2026: its edition's year
        ("fee in the year prior to 2026", ["year"]),
        ("fee preceding 2026", ["year"]),
        ("fee the previous year to 2026", ["year"]),
        ("fee the previous year to 2027", []),  # not also "previous year": the phrase is one ask
        ("last year's late fee before 2026", ["year"]),
        ("last year's late fee before 2027", []),
        ("fee the year after 2025", []),
        ("fee the year following 2026", ["year"]),
        ("fees for 2026", []),
        ("before 2026 what changed", []),
        ("the fee the year before last", []),
        ("the fee the year before £2027", []),  # an amount, not a year
        ("the fee the year before 2027 pounds", []),
        ("the fee the year before 1850", []),
    ],
)
def test_the_year_before_or_after_a_year_asks_for_that_year(index, query, notes):
    assert check(index, query, [doc_hit(1, "cards/fees")]).notes == notes


def test_the_year_before_phrase_keeps_the_qualifiers_inside_it(index):
    query = "last year's euro fee before 2027"
    assert check(index, query, [doc_hit(1, "cards/abroad")]).notes == ["qualifier_unattested"]
    strict = check(ScopeIndex.build(DOCS, STRICT), query, [doc_hit(1, "cards/abroad")])
    assert strict.rule == "qualifier_unattested" and strict.reason == "below_gate"


def test_the_year_before_a_year_refuses_when_strict_and_a_past_request_takes_any_edition():
    old = span("cards/fees", "Old fees.", "2025-01-01")
    query, top = "card fees in the year before 2026", [doc_hit(1, "cards/fees")]
    assert check(ScopeIndex.build(DOCS, STRICT), query, top).reason == "below_gate"
    index = ScopeIndex.build([*DOCS, old], ON)
    assert index.check(query, top).notes == ["year"]
    assert index.check(query, top, past=True).notes == []
    assert index.check("fee in the year before 2025", top, past=True).notes == ["year"]


def test_a_span_that_states_the_qualifier_is_enough_without_its_document(index):
    own = hit(1, document_id="unknown/doc", text="Fees are paid in euros.")
    assert check(index, "fee in euros", [own]).kept == [own]


CASES = {
    "other_bank": ("rate at HSBC", "out_of_scope"),
    "unknown_product": ("a Platinum card", "below_gate"),
    "own_account": ("what is my balance", "out_of_scope"),
    "action_request": ("close my account", "out_of_scope"),
    "qualifier_unattested": ("fee in US dollars", "below_gate"),
    "year": ("fee in 2027", "below_gate"),
}


def test_the_defaults_refuse_other_banks_and_unknown_products_and_flag_the_rest():
    assert Scope().enabled is True
    assert Scope().actions == {
        "other_bank": "refuse",
        "unknown_product": "refuse",
        "own_account": "flag",
        "action_request": "refuse",
        "qualifier_unattested": "flag",
        "year": "flag",
    }
    assert set(CASES) == set(SCOPE_ACTIONS)


@pytest.mark.parametrize("rule", list(CASES))
@pytest.mark.parametrize("action", ["refuse", "flag", "off"])
def test_each_rule_refuses_flags_or_is_off(rule, action):
    query, reason = CASES[rule]
    h = doc_hit(1, "cards/fees")
    cfg = Scope(actions=dict.fromkeys(SCOPE_ACTIONS, "off") | {rule: action})
    verdict = check(ScopeIndex.build(DOCS, cfg), query, [h])
    assert verdict.hits == ([] if action == "off" else [rule])
    assert verdict.reason == (reason if action == "refuse" else None)
    assert verdict.rule == (rule if action == "refuse" else None)
    assert verdict.notes == ([rule] if action == "flag" else [])
    if action != "refuse":
        assert verdict.kept == [h]


def test_an_override_keeps_the_other_defaults_and_a_bad_one_fails_at_load():
    assert Scope(actions={"year": "refuse"}).actions["qualifier_unattested"] == "flag"
    for bad in ({"years": "flag"}, {"year": "drop"}, ["year"]):
        with pytest.raises(ValueError, match=r"provider\.scope"):
            Scope(actions=bad)
    with pytest.raises(ValueError, match=r"provider\.scope\.enabled"):
        Scope(enabled="yes")


def test_disabled_scope_builds_nothing():
    assert ScopeIndex.build(DOCS, Scope(enabled=False)) is None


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
        ("Can I withdraw £ 2000 in one day?", "You can withdraw cash."),
        ("Can I send 2000 pounds abroad?", "You can send money abroad."),
        ("Can I send GBP 2000 abroad?", "You can send money abroad."),
        ("Can I send 2000 GBP abroad?", "You can send money abroad."),
        ("Can I send 2025 euros?", "Payments in euros are fine."),  # ambiguous: fail open
        ("Can I pay €2025 by card?", "Card payments in euros are fine."),
        ("Can I withdraw £2,000?", "You can withdraw cash."),
        ("Are there minor charges for a direct debit?", "A direct debit is free."),
    ],
)
def test_an_amount_is_not_a_year(query, text):
    own = hit(1, document_id="d/x", text=text)
    verdict = check(ScopeIndex.build([], STRICT), query, [own])
    assert verdict.kept == [own] and verdict.hits == []


def test_a_real_year_still_needs_attesting():
    own = hit(1, document_id="d/x", text="Rates are set.")
    assert check(ScopeIndex.build([], STRICT), "rates in 2027", [own]).reason == "below_gate"
    assert check(ScopeIndex.build([], STRICT), "rates for under 18", [own]).reason == "below_gate"
    assert check(ScopeIndex.build([], ON), "rates in 2027", [own]).notes == ["year"]


OLD = span("cards/fees-2025", "The late fee was 15 pounds.", "2025-01-01")
NEW = span("cards/fees-2026", "The late fee is 12 pounds.", "2026-01-01")


@pytest.mark.parametrize(
    ("query", "as_of"), [("late fee in 2025", None), ("late fee last year", None)]
)
def test_a_past_request_is_not_held_to_the_year_of_the_edition_it_returned(query, as_of):
    index = ScopeIndex.build([OLD, NEW], STRICT)
    h = doc_hit(1, "cards/fees-2026")  # a current edition that does not state 2025
    assert index.check(query, [h], past=True, as_of=as_of).hits == []
    assert index.check(query, [h]).rule == "year"  # the same question without a past view


def test_the_as_of_year_counts_and_a_year_no_edition_holds_still_flags():
    index = ScopeIndex.build([NEW], STRICT)
    h = doc_hit(1, "cards/fees-2026")
    assert index.check("late fee in 2024", [h], past=True, as_of="2024-06-01").hits == []
    assert index.check("late fee in 2023", [h], past=True, as_of="2024-06-01").rule == "year"
    flag = ScopeIndex.build([NEW], ON).check("late fee in 2023", [h], past=True)
    assert flag.reason is None and flag.notes == ["year"]


def test_view_survives_a_concurrent_cache_clear(index):
    class ClearsAfterStore(dict):  # another thread's clear() lands between store and return
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            self.clear()

    index._views = ClearsAfterStore()
    assert index._view(frozenset({"public"}))[0]

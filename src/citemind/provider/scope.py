"""A typed scope guard: six query-time rules, no model. Each fails open and names itself.

other_bank            another bank is named; refuse: none, reason out_of_scope
unknown_product       a tier or segment word beside a product noun that no served document uses
                      beside a product noun (Platinum card, Junior ISA, business loan when the
                      corpus says only "business days"); refuse: none, below_gate
own_account           the caller's own account state is asked; refuse: none, out_of_scope
action_request        a request to act on the caller's account or money (close my account, send
                      £50); a how-to or policy question is not one; refuse: none, out_of_scope
qualifier_unattested  a currency, segment or channel in the query that a span and its document lack
year                  a year, last year or next year that a span and its document lack; the year
                      before or after 2025 asks for 2024 or 2026; a past request (as_of,
                      include_superseded) also accepts the as_of year, any edition's year and last
                      year

Each rule's action (config provider.scope.actions) is refuse, flag or off. flag keeps every span
and returns found with the rule as a note; ground() then sets low_confidence true. For the two
qualifier rules, flag fires when the top kept span does not attest the words, and refuse drops the
unattested spans (none, below_gate, when none remain). A currency, segment or channel is attested by
the span or any span of its document; a year only by the span's own text or its edition's dates, so
a current edition that mentions an old year elsewhere does not answer for that year.

A word outside the closed lists here never blocks a question.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from citemind.config import SCOPE_ACTIONS, Scope
from citemind.provider.server.ground import Hit
from citemind.provider.spans import Span

BANKS = Path(__file__).parent / "data" / "banks.txt"
# A question about moving to us from another bank is ours, so a bank name beside these is allowed.
_SWITCH = re.compile(r"\b(?:switch\w*|transfer\w*|send\w*|pay\w*|move\w*|mov\w+|close\w*)\b")
_NOUN = r"(?:card|account|isa|bond|loan|mortgage|overdraft|saver)s?"
_PRODUCT = re.compile(rf"(?=\b([a-z][a-z-]*)\s+(?:([a-z][a-z-]*)\s+)?({_NOUN})\b)")
# Words that name a product tier or customer segment. Only these can make a product unknown.
VARIANTS = frozenset(
    {
        *("platinum", "gold", "silver", "black", "titanium", "metal", "junior", "student"),
        *("youth", "teen", "teenage", "child", "children", "kids", "graduate", "business"),
        *("corporate", "commercial", "company", "joint", "islamic", "lifetime", "shares"),
        *("buy-to-let", "car", "payday", "bridging"),
    }
)
# Own-account state is a lookup: a question or request word right before "my <state noun>". A policy
# question that only mentions "my limit" ("can I set my own overdraft limit?") is the corpus's job.
_STATE = r"(?:balance|transactions?|payments?|account number|card number|sort code|limit|statement|"
_STATE += r"application|complaint(?: \d+)?|pin)"
_ASK = r"(?:what(?:'s| is| was| are| were)|how much (?:is|was|are|do i have)|has|have|did|"
_ASK += r"where(?:'s| is))"
_DO = r"(?:^\s*|\b(?:can|could|would|will) you |\bplease )"
_DO += r"(?:show(?: me)?|tell me|read(?: out| me)?|give me|list|check)"
_OWN = re.compile(
    rf"(?:\b{_ASK}|{_DO})\s+(?:(?:me|out|the|all)\s+){{0,2}}my (?:\w+ ){{0,2}}?{_STATE}\b"
)
# An action request: a verb at the start, after only please, can you or I want you to, then the
# caller's account or an amount within a few words. Any question word makes it a policy question.
_VERB = r"(?:transfer|send|pay|move|close|cancel|block|unblock|freeze|unfreeze|change|update|"
_VERB += r"increase|raise|lower|reduce|stop|delete|remove|reset|set up|activate|withdraw|switch)"
_LEAD = r"(?:please |kindly )?(?:(?:can|could|would|will) you (?:please )?|"
_LEAD += r"i (?:want|need|would like|'d like) you to (?:please )?)?"
_NOT_OBJ = r"(?!(?:limits?|fees?|charges?|rules?|times?|rates?|of|banking)\b)"
_AMOUNT = r"(?:my\b|£\s?\d|\d[\d,.]*\s*(?:pounds?|quid|gbp)\b)"
_ACTION = re.compile(rf"^\s*{_LEAD}{_VERB}\s+{_NOT_OBJ}(?:\S+\s+){{0,4}}?{_AMOUNT}")
_POLICY = re.compile(
    r"\b(?:how|what|why|when|where|which|who|does|do i|did|will(?! you)|can i|could i|may i|"
    r"is (?:there|it|that|this)|are there|am i|should|if|unless|without|whether|allowed|ever|"
    r"automatically)\b"
)
_HOW_TO = re.compile(r"^\s*(?:how (?:do|can|to|would)|where (?:do|can)|what (?:do|should) i)\b")
# A year is not an amount: no currency sign or code, point or comma before it, no digit, comma
# or currency word after.
_YEAR = re.compile(
    r"(?<![\d£$€.,])(?<![£$€] )(?<!gbp )(?<!usd )(?<!eur )((?:19|20)\d\d)(?![\d,])"
    r"(?!\s*(?:pounds?|quid|gbp|euros?|eur|dollars?|usd|%|k\b|p\b))",
    re.I,
)
# The year before or after a year asks for the year beside it, not the year it names.
_ANCHOR = r" ((?:19|20)\d\d)(?![\d,])"
_BEFORE = re.compile(
    rf"\b(?:year (?:before|prior to|preceding)|previous year to|preceding|"
    rf"last year['’]?s\b(?:\s+\S+){{0,4}}?\s+before){_ANCHOR}",
    re.I,
)
_AFTER = re.compile(rf"\byear (?:after|following){_ANCHOR}", re.I)
_YEARISH = ("year:", "time:")  # the year rule's share of what a query states
REASONS = {
    "other_bank": "out_of_scope",
    "unknown_product": "below_gate",
    "own_account": "out_of_scope",
    "action_request": "out_of_scope",
    "qualifier_unattested": "below_gate",
    "year": "below_gate",
}
# slot -> group -> pattern. A group is attested by any of its words (euro, euros, EUR, the sign).
SLOTS: dict[str, dict[str, str]] = {
    "currency": {
        "euro": r"euros?|eur",
        "dollar": r"dollars?|usd",
        "yen": r"yen|jpy",
        "franc": r"swiss francs?|chf",
    },
    "time": {
        "next_year": r"next (?:calendar |financial |tax )?year",
        "last_year": r"(?:last|previous|prior) (?:calendar |financial |tax )?year|a year ago|"
        r"before this year",
    },
    "segment": {
        "business": r"business(?! days?\b| hours?\b)|sole traders?|limited compan(?:y|ies)",
        "student": r"students?",
        "under_18": r"under[- ]?(?:18|eighteen)|minors|a minor|teenagers?",
        "joint": r"joint",
    },
    "channel": {
        "smart_speaker": r"smart speakers?|alexa|google home",
        "whatsapp": r"whatsapp",
        "telegram": r"telegram",
        "smartwatch": r"smart ?watch(?:es)?|apple watch",
    },
}
# A sign stands before its amount (€25), so it needs no boundary after it.
_SIGNS = {"currency:euro": "€", "currency:dollar": r"\$"}
_GROUPS = {
    f"{slot}:{name}": re.compile(
        rf"(?<![\w$€])(?:{pat})(?![\w])"
        + (f"|{_SIGNS[key]}" if (key := f"{slot}:{name}") in _SIGNS else ""),
        re.I,
    )
    for slot, groups in SLOTS.items()
    for name, pat in groups.items()
}


@dataclass(frozen=True)
class Verdict:
    """reason is None when the question may go on. kept and notes: what ground() goes on with.
    hits: every rule that refused, flagged or dropped a span, for the log and the counters."""

    reason: str | None = None
    rule: str | None = None
    kept: list[Hit] = field(default_factory=list)
    dropped: list[Hit] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    hits: list[str] = field(default_factory=list)


def _singular(noun: str) -> str:
    return noun.removesuffix("s")


def _near_product(text: str) -> set[str]:
    """The two words before each product noun: 'student current account' gives student, current."""
    return {word for m in _PRODUCT.finditer(text) for word in (m[1], m[2]) if word}


def _asks(query: str) -> set[str]:
    """What a query states, with the year before or after a year read as that year."""
    years = set()

    def beside(m: re.Match, step: int) -> str:
        if not _YEAR.match(m.string, m.start(1)):  # an amount (the year before 2025 pounds)
            return m[0]
        years.add(f"year:{int(m[1]) + step}")
        return " "

    text = _AFTER.sub(lambda m: beside(m, 1), _BEFORE.sub(lambda m: beside(m, -1), query))
    other = {a for a in _attests(query) if not a.startswith(_YEARISH)}  # words inside the phrase
    return other | {a for a in _attests(text) if a.startswith(_YEARISH)} | years


def _attests(text: str) -> set[str]:
    """The slot groups and years a text states."""
    found = {name for name, pattern in _GROUPS.items() if pattern.search(text)}
    return found | {f"year:{y}" for y in _YEAR.findall(text)}


class ScopeIndex:
    """What the served corpus says, built once per snapshot; a query costs a few regex scans.

    Facts are kept per label set and a check reads only the sets the caller's labels may see,
    so a hidden document never changes a reply.
    """

    def __init__(self, cfg: Scope, spans: Iterable[Span]):
        self.cfg = cfg
        names = [n for n in BANKS.read_text().lower().splitlines() if n and n[0] != "#"]
        names.sort(key=len, reverse=True)  # "lloyds bank" before "lloyds"
        self.banks = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)")
        self._facts: dict[frozenset, tuple[set, set, dict]] = {}
        for s in spans:
            text = f"{s.title}\n{s.text}"
            low = text.lower()
            named, vocabulary, attested = self._facts.setdefault(s.labels, (set(), set(), {}))
            named.update(self.banks.findall(low))
            vocabulary.update(_near_product(low))  # "business days" does not offer a business loan
            doc = attested.setdefault(s.doc_id, set())
            doc |= _attests(text)
            if year := _YEAR.search(s.effective_date):
                doc.add(f"year:{year[1]}")
        self._views: dict[frozenset | None, tuple[set, set, dict]] = {}

    @classmethod
    def build(cls, spans: Iterable[Span], cfg: Scope) -> ScopeIndex | None:
        return cls(cfg, spans) if cfg.enabled else None

    def _view(self, labels: frozenset | None):
        """The facts of every span the labels may see; None sees all."""
        if (view := self._views.get(labels)) is None:  # no re-read: another thread may clear()
            named, vocabulary, attested = set(), set(), {}
            for ls, (n, v, a) in self._facts.items():
                if labels is None or ls <= labels:
                    named |= n
                    vocabulary |= v
                    for doc, got in a.items():
                        attested.setdefault(doc, set()).update(got)
            if len(self._views) > 64:
                self._views.clear()
            view = self._views[labels] = named, vocabulary, attested
        return view

    def check(
        self,
        query: str,
        kept: list[Hit],
        labels: frozenset | None = None,
        as_of: str | None = None,
        past: bool = False,
    ) -> Verdict:
        low = query.lower()
        named, vocabulary, attested = self._view(labels)
        plain = {  # rules on the query alone
            # a bank a visible document names is not "another bank"
            "other_bank": any(m not in named for m in self.banks.findall(low))
            and not _SWITCH.search(low),
            "unknown_product": self._unknown_product(low, vocabulary),
            "own_account": _own_account(low),
            "action_request": bool(_ACTION.search(low)) and not _POLICY.search(low),
        }
        asked = _asks(query)
        old: set[str] = set()  # a past request asks about old editions: their years attest all
        if past:
            old = {a for got in attested.values() for a in got if a.startswith("year:")}
            old |= {"time:last_year"} | ({f"year:{as_of[:4]}"} if as_of else set())
        wanted = {
            "qualifier_unattested": {a for a in asked if not a.startswith(_YEARISH)},
            "year": {a for a in asked if a.startswith(_YEARISH)} - old,
        }
        kept, dropped, notes, hits = list(kept), [], [], []
        for rule in SCOPE_ACTIONS:
            action = self.cfg.actions[rule]
            if action == "off":
                continue
            if rule in plain:
                if not plain[rule]:
                    continue
                good, bad = kept, []
            else:
                doc_wide = rule == "qualifier_unattested"
                good = [h for h in kept if wanted[rule] <= self._stated(h, attested, doc_wide)]
                bad = [h for h in kept if h not in good]
                if not bad or (action == "flag" and kept[0] in good):
                    continue  # a flag reads the top span: the one a host quotes first
            hits.append(rule)
            if action == "flag":
                notes.append(rule)
            elif rule in plain or not good:
                return Verdict(REASONS[rule], rule, [] if bad else kept, dropped + bad, hits=hits)
            else:
                kept, dropped = good, dropped + bad
        return Verdict(kept=kept, dropped=dropped, notes=notes, hits=hits)

    @staticmethod
    def _unknown_product(low: str, vocabulary: set) -> bool:
        """A tier or segment word beside a product noun, that no served document uses beside one."""
        return any(
            word in VARIANTS and word not in vocabulary and f"{word}s" not in vocabulary
            for word in _near_product(low)
        )

    @staticmethod
    def _stated(hit: Hit, attested: dict, doc_wide: bool = True) -> set[str]:
        own = _attests(f"{hit.title}\n{hit.heading_path}\n{hit.text}")
        if doc_wide:
            return own | attested.get(hit.document_id, set())
        years = [
            int(m[1]) for d in (hit.effective_date, hit.valid_until or "") if (m := _YEAR.match(d))
        ]
        return own | {f"year:{y}" for y in range(min(years, default=0), max(years, default=-1) + 1)}


def _own_account(low: str) -> bool:
    return bool(_OWN.search(low)) and not _HOW_TO.match(low)

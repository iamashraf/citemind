"""A typed scope guard: four query-time rules, no model. Each fails open and names itself.

banks         another bank is named: none, reason out_of_scope
own_account   the caller's own account state is asked: found, with the note own_account
catalogue     a tier or segment word beside a product noun that no served document uses (Platinum
              card, Junior ISA, student account): none, below_gate
qualifiers    a currency, year, segment or channel in the query that a span and its document lack:
              the span is dropped; if none remain, none, below_gate

A word outside the closed lists here never blocks a question.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from citemind.config import Scope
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
_OWN = re.compile(
    r"\bmy (?:\w+ ){0,2}?(?:balance|transactions?|account number|sort code|limit|statement|"
    r"application|complaint \d+|pin)\b"
)
_HOW_TO = re.compile(r"^\s*(?:how (?:do|can|to|would)|where (?:do|can)|what (?:do|should) i)\b")
_WORD = re.compile(r"[a-z][a-z-]*")
# A year is not an amount: no currency sign, point or comma before it, no digit or comma after.
_YEAR = re.compile(r"(?<![\d£$€.,])((?:19|20)\d\d)(?![\d,])")
# slot -> group -> pattern. A group is attested by any of its words (euro, euros, EUR, the sign).
SLOTS: dict[str, dict[str, str]] = {
    "currency": {
        "euro": r"euros?|eur",
        "dollar": r"dollars?|usd",
        "yen": r"yen|jpy",
        "franc": r"swiss francs?|chf",
    },
    "time": {"next_year": r"next year", "last_year": r"last year"},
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
    """reason is None when the question may go on. kept and notes: what ground() goes on with."""

    reason: str | None = None
    rule: str | None = None
    kept: list[Hit] = field(default_factory=list)
    dropped: list[Hit] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _singular(noun: str) -> str:
    return noun.removesuffix("s")


def _near_product(text: str) -> set[str]:
    """The two words before each product noun: 'student current account' gives student, current."""
    return {word for m in _PRODUCT.finditer(text) for word in (m[1], m[2]) if word}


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
            vocabulary.update(_WORD.findall(low))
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
        if labels not in self._views:
            named, vocabulary, attested = set(), set(), {}
            for ls, (n, v, a) in self._facts.items():
                if labels is None or ls <= labels:
                    named |= n
                    vocabulary |= v
                    for doc, got in a.items():
                        attested.setdefault(doc, set()).update(got)
            if len(self._views) > 64:
                self._views.clear()
            self._views[labels] = named, vocabulary, attested
        return self._views[labels]

    def check(self, query: str, kept: list[Hit], labels: frozenset | None = None) -> Verdict:
        low = query.lower()
        named, vocabulary, attested = self._view(labels)
        # a bank a visible document names is not "another bank"
        other = any(m not in named for m in self.banks.findall(low))
        if self.cfg.banks and other and not _SWITCH.search(low):
            return Verdict("out_of_scope", "banks", kept)
        if self.cfg.catalogue and self._unknown_product(low, vocabulary):
            return Verdict("below_gate", "catalogue", kept)
        notes = ["own_account"] if self.cfg.own_account and _own_account(low) else []
        if not self.cfg.qualifiers:
            return Verdict(kept=kept, notes=notes)
        asked = _attests(query)
        if not asked:
            return Verdict(kept=kept, notes=notes)
        good = [h for h in kept if asked <= self._stated(h, attested)]
        bad = [h for h in kept if h not in good]
        if not good:
            return Verdict("below_gate", "qualifiers", [], bad)
        return Verdict(kept=good, dropped=bad, notes=notes)

    @staticmethod
    def _unknown_product(low: str, vocabulary: set) -> bool:
        """A tier or segment word beside a product noun, that no served document uses at all."""
        return any(
            word in VARIANTS and word not in vocabulary and f"{word}s" not in vocabulary
            for word in _near_product(low)
        )

    @staticmethod
    def _stated(hit: Hit, attested: dict) -> set[str]:
        doc = attested.get(hit.document_id, set())
        return doc | _attests(f"{hit.title}\n{hit.heading_path}\n{hit.text}")


def _own_account(low: str) -> bool:
    return bool(_OWN.search(low)) and not _HOW_TO.match(low)

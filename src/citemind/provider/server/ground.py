"""The /v1/ground call: evidence for a host, never prose. The host decides labels."""

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from citemind.config import Provider
from citemind.provider.server import rails
from citemind.provider.server.contract import GroundRequest, count_scope, provider_info
from citemind.provider.spans import evidence_sha256, in_view, normalise

if TYPE_CHECKING:
    from citemind.provider.scope import ScopeIndex

log = logging.getLogger("citemind.provider")
ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9._:@#/-]{1,200}$")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Hit:
    """One visible, current span with its dense score. text is verbatim; ground() normalises."""

    id: str
    text: str
    document_id: str
    title: str
    heading_path: str
    labels: tuple[str, ...]
    effective_date: str
    superseded_by: str | None
    score: float
    valid_until: str | None = None


GATE_SPANS = 2  # the answerability gate scores the top two hits: that is what min_logit measured


class DeadlineExceeded(Exception):
    """The retriever ran out of time: the reply is none with reason deadline."""


class Retriever(Protocol):
    """An immutable view of the corpus. One request uses one retriever from start to end."""

    @property
    def index_version(self) -> str: ...

    @property
    def labels(self) -> frozenset[str]:
        """Every label held by any document, for capabilities."""
        ...

    @property
    def scope(self) -> ScopeIndex | None:
        """The typed scope guard over the current editions, or None when it is off."""
        ...

    @property
    def past_scope(self) -> ScopeIndex | None:
        """The guard over every edition held, superseded ones too: for as_of and
        include_superseded requests only."""
        ...

    def search(
        self,
        query: str,
        labels: frozenset[str],
        k: int,
        timeout: float,
        include_superseded: bool = False,
        as_of: str | None = None,
    ) -> list[Hit]:
        """At most k hits, best first. Hidden spans are never returned, and a superseded one only
        when include_superseded or as_of asks for it (E9 to E11).

        Raises DeadlineExceeded when slower than timeout seconds."""
        ...


class Gate(Protocol):
    """An optional second stage: is the question answerable from the top hits?"""

    def passes(self, question: str, hits: list[Hit], timeout: float) -> bool:
        """Raises DeadlineExceeded when slower than timeout seconds. Any other error means 503."""
        ...


def _reply(
    retriever: Retriever, cfg: Provider, status: str, evidence: list[dict] | None = None, **extra
) -> dict:
    return {
        "status": status,
        **extra,
        "evidence": evidence or [],
        "index_version": retriever.index_version,
        "provider": provider_info(cfg),
    }


def _none(retriever: Retriever, cfg: Provider, reason: str) -> dict:
    return _reply(retriever, cfg, "none", reason=reason)


def _evidence(hit: Hit) -> dict:
    text = normalise(hit.text)
    return {
        "id": hit.id,
        "text": text,
        "sha256": evidence_sha256(hit.text),
        "document_id": hit.document_id,
        "title": hit.title,
        "heading_path": hit.heading_path,
        "labels": list(hit.labels),
        "effective_date": hit.effective_date if _DATE.fullmatch(hit.effective_date) else None,
        "superseded_by": hit.superseded_by,
        "valid_until": hit.valid_until,
        "score": hit.score,
    }


def _ground(
    retriever: Retriever,
    request: GroundRequest,
    cfg: Provider,
    deadline_at: float,
    clock: Callable[[], float] = time.monotonic,
    gate: Gate | None = None,
    by: dict | None = None,
) -> dict:
    """deadline_at is on clock: the moment the host's time is spent, queue and body read included.

    A none reply carries one reason: refused (an input rail stopped the query), deadline,
    not_in_corpus, below_gate (the score gate, the scope guard or the answerability gate),
    out_of_scope (the scope guard names another bank) or item_too_long.
    The host treats refused as a plain decline.

    Raises when the retriever or the gate fails: the caller turns that into a 503, never a decline.
    by["gate"] names which gate refused (dense, scope_<rule> or answerability), for the log only;
    by["scope"] lists every scope rule that refused, flagged or dropped a span.
    """
    by = {} if by is None else by
    if gate and request.past:  # the gate never trained on old editions: dense score only (logged)
        gate, by["gate"] = None, "skipped_past"
    if rule := rails.check(request.query):  # a refusal is an answer, never an error
        log.info("refused rule=%s", rule)  # the rule name only, never the query
        return _none(retriever, cfg, "refused")
    if cfg.min_score is None:  # the gate is measured, never guessed
        raise ValueError("min_score is unset")
    remaining = deadline_at - clock()
    if remaining <= 0:
        return _none(retriever, cfg, "deadline")
    try:
        k = max(request.max_items, GATE_SPANS) if gate else request.max_items
        started = clock()
        try:
            hits = retriever.search(
                request.query,
                request.labels,
                k,
                remaining,
                request.include_superseded,
                request.as_of,
            )
        finally:
            by["retrieve"] = clock() - started
    except DeadlineExceeded:
        return _none(retriever, cfg, "deadline")
    if clock() >= deadline_at:  # a late answer is no answer (S9)
        return _none(retriever, cfg, "deadline")
    if not hits:
        return _none(retriever, cfg, "not_in_corpus")
    if any(
        not h.labels
        or not set(h.labels) <= request.labels
        or not in_view(
            h.effective_date,
            h.superseded_by,
            h.valid_until,
            request.include_superseded,
            request.as_of,
        )
        for h in hits
    ):
        raise ValueError("retriever returned a hidden hit or one outside the view")  # fail closed
    kept = [h for h in hits if h.score >= cfg.min_score]
    if not kept:
        by["gate"] = "dense"
        return _none(retriever, cfg, "below_gate")
    notes: list[str] = []
    guard = retriever.past_scope if request.past else retriever.scope
    if guard:  # the typed guard: no model, set lookups and regex scans
        verdict = guard.check(request.query, kept, request.labels, request.as_of, request.past)
        by["scope"] = verdict.hits
        count_scope(verdict.hits)
        if verdict.reason:
            by["gate"] = f"scope_{verdict.rule}"
            return _none(retriever, cfg, verdict.reason)
        kept, notes = verdict.kept, list(verdict.notes)
        hits = kept  # the gate scores only what the scope rules kept
    flagged = bool(notes)  # a scope rule flagged the reply: notes holds only its rules here
    if gate:  # scored outside any retriever state; a scorer error propagates and becomes a 503
        started = clock()
        try:
            answerable = gate.passes(request.query, hits[:GATE_SPANS], deadline_at - clock())
        except DeadlineExceeded:
            return _none(retriever, cfg, "deadline")
        finally:
            by["model"] = clock() - started
        if clock() >= deadline_at:
            return _none(retriever, cfg, "deadline")
        if not answerable:
            by["gate"] = "answerability"
            return _none(retriever, cfg, "below_gate")
    evidence: list[dict] = []
    seen: set[str] = set()
    for hit in kept[: request.max_items]:
        if not ID_PATTERN.match(hit.id) or not hit.id.startswith(f"{cfg.name}:"):
            raise ValueError("retriever returned a bad evidence id")
        item = _evidence(hit)
        if hit.id in seen:  # ids are unique within a response (B4)
            continue
        if len(item["text"]) > cfg.limits.max_item_chars:
            notes.append("item_too_long")
            continue
        seen.add(hit.id)
        evidence.append(item)
    if not evidence:  # every hit was too long: the corpus has the answer, so not below_gate
        return _reply(retriever, cfg, "none", reason="item_too_long", notes=notes)
    extra: dict = {"notes": notes} if notes else {}
    low = cfg.low_confidence_score
    if low is not None:  # score-gated: an explicit boolean on every found reply, never absent
        extra["low_confidence"] = evidence[0]["score"] < low
    if flagged:  # a flag is never a confident answer, score-gated or not
        extra["low_confidence"] = True
    return _reply(retriever, cfg, "found", evidence=evidence, **extra)


def _past(request: GroundRequest, reply: dict) -> str:
    """The log suffix of a past-period request: its view and how many old editions it returned."""
    if not request.past:
        return ""
    old = sum(bool(e["superseded_by"]) for e in reply.get("evidence", []))
    return f" as_of={request.as_of or '-'} all={request.include_superseded} old={old}"


def ground(
    retriever: Retriever,
    request: GroundRequest,
    cfg: Provider,
    deadline_at: float,
    clock: Callable[[], float] = time.monotonic,
    gate: Gate | None = None,
    by: dict | None = None,
) -> dict:
    """Answer one request and log its outcome for shadow comparison: ids, never the query.

    by gets retrieve and model (seconds) for the v0.6 timings; ground leaves it to the caller."""
    by = {} if by is None else by
    reply = _ground(retriever, request, cfg, deadline_at, clock, gate, by)
    log.info(
        "ground status=%s reason=%s gate=%s scope=%s low=%s ids=%s%s",
        reply["status"],
        reply.get("reason", "-"),
        by.get("gate", "-"),
        ",".join(by.get("scope", ())) or "-",  # rule names only, never the query
        bool(reply.get("low_confidence")),
        ",".join(e["id"] for e in reply.get("evidence", [])) or "-",
        _past(request, reply),
    )
    return reply

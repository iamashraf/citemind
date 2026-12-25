"""The /v1 wire contract: request validation, error bodies and capabilities."""

import threading
import unicodedata
from dataclasses import dataclass
from importlib.metadata import version

from citemind.config import SCOPE_ACTIONS, Limits, Provider
from citemind.provider.ingest_record import (
    DOC_ID_PATTERN,
    MAX_LABELS,
    RESERVED,
    TOMBSTONES_PER_DOCUMENT,
    max_body_bytes,
    max_spans,
)
from citemind.provider.server.latency import Latency
from citemind.provider.spans import is_iso_date

CONTRACT = "0.6"
RETRY_MS = 1000
RETRY_AFTER = {"Retry-After": str(RETRY_MS // 1000)}  # on every 429 and 503
MAX_LABEL_CHARS = 64
_SCOPE_HITS = dict.fromkeys(SCOPE_ACTIONS, 0)  # per scope rule since process start
_SCOPE_LOCK = threading.Lock()


def count_scope(rules: list[str]) -> None:
    with _SCOPE_LOCK:
        for rule in rules:
            _SCOPE_HITS[rule] += 1


def scope_hits() -> dict[str, int]:
    with _SCOPE_LOCK:
        return dict(_SCOPE_HITS)


PRE_ROUTE_ERRORS = {  # for errors raised before a route runs, so they too use the JSON schema
    400: "invalid",
    408: "timeout",
    414: "uri_too_long",
    431: "headers_too_large",
    501: "not_implemented",
    505: "http_version",
}


class Invalid(Exception):
    """The request breaks the contract. The argument is a fixed field name, never user text."""


class Unsupported(Invalid):
    """A narrowing field this provider does not support (422 unsupported_field)."""


@dataclass(frozen=True)
class GroundRequest:
    query: str
    labels: frozenset[str]
    deadline_ms: int  # clamped to limits.max_deadline_ms
    max_items: int  # clamped to limits.max_items
    as_of: str | None = None  # UTC date: the editions in force that day (E9)
    include_superseded: bool = False  # current and superseded editions (E11)
    timings: bool = False  # v0.6: add timings_ms and cache to the reply

    @property
    def past(self) -> bool:
        return bool(self.as_of or self.include_superseded)


def error_body(code: str, field: str | None = None, request_id: str | None = None) -> dict:
    body: dict = {"error": code}
    if field:
        body["field"] = field
    if code in ("busy", "overloaded", "unavailable"):
        body["retry_after_ms"] = RETRY_MS
    if request_id:
        body["request_id"] = request_id
    return body


def _int(body: dict, key: str, default: int | None = None) -> int:
    value = body.get(key, default)
    if type(value) is not int or value < 1:
        raise Invalid(key)
    return value


def validate(body: object, limits: Limits) -> GroundRequest:
    """The request as the contract allows it. Unknown fields are ignored (B1)."""
    if not isinstance(body, dict):
        raise Invalid("body")
    query = body.get("query")
    if not isinstance(query, str) or not 0 < len(query) <= limits.max_query_chars:
        raise Invalid("query")
    try:
        query.encode()  # a lone surrogate cannot be sent on
    except UnicodeEncodeError:
        raise Invalid("query") from None
    if all(unicodedata.category(c)[0] in "ZC" for c in query):  # blanks alone are no question
        raise Invalid("query")
    labels = body.get("labels")
    if (
        not isinstance(labels, list)
        or not 0 < len(labels) <= MAX_LABELS
        or not all(isinstance(x, str) and x.strip() and len(x) <= MAX_LABEL_CHARS for x in labels)
    ):
        raise Invalid("labels")
    deadline = _int(body, "deadline_ms")
    items = _int(body, "max_items", limits.max_items)
    as_of = body.get("as_of")  # null is not absent (E9, rev 7)
    if "as_of" in body and not (isinstance(as_of, str) and is_iso_date(as_of)):
        raise Invalid("as_of")
    flag = body.get("include_superseded", False)
    if not isinstance(flag, bool):
        raise Invalid("include_superseded")
    # tags narrow the result: ignoring them would widen it, so refuse (B1)
    tags = body.get("tags", [])
    if not isinstance(tags, list):
        raise Invalid("tags")
    if tags:
        raise Unsupported("tags")
    timings = body.get("timings", False)
    if type(timings) is not bool:
        raise Invalid("timings")
    if (
        body.get("cache", "bypass") != "bypass"
    ):  # there is no answer cache: every call does the work
        raise Invalid("cache")
    return GroundRequest(
        query,
        frozenset(labels),
        min(deadline, limits.max_deadline_ms),
        min(items, limits.max_items),  # clamped, never rejected (S2)
        as_of,
        flag,
        timings,
    )


def provider_info(cfg: Provider) -> dict:
    return {"name": cfg.name, "version": version("citemind")}


def capabilities(
    cfg: Provider,
    index_version: str,
    labels: frozenset[str],
    latency: Latency,
    ingest: bool = False,
) -> dict:
    lim = cfg.limits
    caps = {
        "contract": CONTRACT,
        "provider": provider_info(cfg),
        "index_version": index_version,
        "provenance": "quotable",
        "labels": sorted(labels),
        "tags": [],
        "limits": {
            "max_query_chars": lim.max_query_chars,
            "max_items": lim.max_items,
            "max_item_chars": lim.max_item_chars,
            "max_deadline_ms": lim.max_deadline_ms,
            "max_body_bytes": lim.max_body_bytes,
            "max_concurrency": lim.max_concurrency,
            "model_concurrency": lim.max_concurrency,  # v0.6: one pool, no queue
            "max_inflight": lim.max_concurrency,
            "queue_max": 0,
        },
        "supports": {
            "draft": False,
            "as_of": True,
            "include_superseded": True,
            "tags": False,
            "shed": True,  # 429 busy when every slot is taken
            "timings": True,
            "evidence_budget": False,  # v0.5: no budget; V5-13 allows the plain reply
            "score_gated": cfg.low_confidence_score
            is not None,  # v0.4 S12: low_confidence is a boolean
        },
        "p95_ms": None,
        "latency": latency.snapshot(),
        # the typed scope guard, visible: its actions and how often each rule fired
        "scope": {"enabled": cfg.scope.enabled, "actions": dict(cfg.scope.actions)},
        "scope_hits": scope_hits(),
        # no admission queue: a full provider answers 503 overloaded at once, nothing waits
        "load": {
            "queue_depth": 0,
            "queue_max": 0,
            "p50_ms": None,
            "p95_ms": None,
            "shed_total": latency.sheds,
        },  # fmt: skip
    }
    if ingest:  # synchronous: embedding one document is fast, so a PUT answers 200
        caps["supports"] |= {"ingest": True, "ingest_async": False, "supersedes_mode": "retain"}
        caps["limits"] |= {
            "max_document_bytes": lim.max_document_bytes,
            "max_documents": lim.max_documents,
            "max_ingest_body_bytes": max_body_bytes(lim.max_document_bytes),
            "max_spans_per_document": max_spans(lim.max_document_bytes),
            "max_total_spans": lim.max_total_spans,
            "max_tombstones": TOMBSTONES_PER_DOCUMENT * lim.max_documents,
            "document_id_pattern": DOC_ID_PATTERN,
            "reserved_ids": list(RESERVED),
        }
        if cfg.ingest_labels is not None:
            caps["ingest_labels"] = sorted(cfg.ingest_labels)
    return caps

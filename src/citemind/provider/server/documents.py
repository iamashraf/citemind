"""The /v1/documents routes: HTTP in, one DocumentStore call, HTTP out. Every write is audited."""

import logging
import re
from datetime import datetime
from email.message import Message
from typing import Protocol
from urllib.parse import parse_qs, unquote

from citemind.provider import purge
from citemind.provider import purge_ledger as ledger
from citemind.provider.ingest_record import Rejected
from citemind.provider.server import rails
from citemind.provider.server.contract import Invalid
from citemind.provider.store import DocumentStore

log = logging.getLogger("citemind.provider")
PREFIX = "/v1/documents"
SAFE_ID = re.compile(r"[a-z0-9._/-]{1,160}")  # an id is logged only in this shape
STATES = ("pending", "indexed", "failed", "withdrawn")


class Exchange(Protocol):
    """The part of the HTTP handler these routes use."""

    command: str
    headers: Message
    trace: str

    def _send(self, status: int, payload: dict, headers: dict | None = None) -> int: ...
    def _fail(self, status: int, code: str, field: str | None = None) -> int: ...
    def _read_json(self, limit: int) -> object: ...
    def _write_denied(self, scope: str = "write") -> int | None: ...


def audit(ex: Exchange, op: str, doc_id: str, **seen: object) -> None:
    """One line per write: ids, counts and hashes only. Never text, title or label values."""
    old, new = str(seen.pop("old", "")), str(seen.pop("new", ""))
    fields = {
        "revision": "-", "sha": "-", "bytes": 0, "labels": 0, "supersedes": 0, "keep": 0,
        "result": "-",
    }  # fmt: skip
    fields |= seen
    shown = doc_id if SAFE_ID.fullmatch(doc_id) else "-"
    log.info(
        "audit op=%s id=%s %s old=%s new=%s trace=%s", op, shown,
        " ".join(f"{k}={v}" for k, v in fields.items()), old[:12] or "-", new[:12] or "-", ex.trace,
    )  # fmt: skip


def _listing(store: DocumentStore, args: dict) -> tuple[int, dict]:
    state, raw = args.get("state", [""])[0], args.get("updated_since", [""])[0]
    if state and state not in STATES:
        raise Rejected(422, "invalid", "state")
    since = None
    if raw:
        try:
            since = datetime.fromisoformat(raw)
        except ValueError:
            raise Rejected(422, "invalid", "updated_since") from None
        if since.tzinfo is None:  # a time without a zone means different things to the two sides
            raise Rejected(422, "invalid", "updated_since")
    found, nxt = store.list(args.get("cursor", [""])[0], state, since)
    return 200, {"documents": found, **({"next": nxt} if nxt else {})}


def _dry_run(args: dict) -> bool:
    """Only true/1 or false/0: anything else must not fall through to a real write."""
    raw = args.get("dry_run", ["false"])[0].lower()
    if raw not in ("true", "1", "false", "0"):
        raise Rejected(422, "invalid", "dry_run")
    return raw in ("true", "1")


def _write(
    ex: Exchange, store: DocumentStore, doc_id: str, args: dict, seen: dict
) -> tuple[int, dict]:
    before = store.snapshot.index_version
    if ex.command == "PUT":
        body = ex._read_json(store.max_body)
        if isinstance(body, dict):
            rev = body.get("revision", 1)
            seen["revision"] = rev if type(rev) is int and rev >= 1 else "-"
            seen["labels"] = len(body["labels"]) if isinstance(body.get("labels"), list) else 0
            seen["keep"] = int(body.get("keep_superseded") is True)
            seen["supersedes"] = (
                len(body["supersedes"]) if isinstance(body.get("supersedes"), list) else 0
            )
        dry = _dry_run(args)
        state, result = store.put(doc_id, body, dry_run=dry)
        if not dry:  # only a stored document is scanned; the scan is advice, never a change
            for rule in rails.scan(body["text"]):
                audit(ex, "scan", doc_id, result=rule)
        op = "dry_run" if dry else "put"
    else:
        state, result = store.withdraw(doc_id, args.get("reason", ["withdrawn"])[0])
        op = "delete"
    audit(ex, op, doc_id, result=result, old=before, new=state["index_version"],
          sha=state.get("record_sha256", "-"), **seen)  # fmt: skip
    if result == "valid":
        keys = ("id", "revision", "record_sha256", "content_sha256", "index_version")
        return 200, {k: state[k] for k in keys} | {"valid": True}
    return 200, state


def _purge(
    ex: Exchange, store: DocumentStore, doc_id: str, on: bool, seen: dict
) -> tuple[int, dict]:
    if not on:
        raise Rejected(422, "unsupported")  # supports.purge is not declared
    req = ledger.parse(ex._read_json(ledger.MAX_BODY))
    seen |= {k: req[k] for k in ("purge_request_id", "reason", "audit_id", "approved_by")}
    reply, counts, result = purge.run(store, doc_id, req)
    op = "purge_dry_run" if req["dry_run"] else "purge"
    audit(ex, op, doc_id, result=result, new=reply.get("index_version", ""),
          purge_id=reply.get("purge_id", "-"), **counts, **seen)  # fmt: skip
    stores = reply.get("stores", {})
    return (202 if set(stores.values()) - {"erased"} else 200), reply  # 202: a store still moves


def serve(
    ex: Exchange, store: DocumentStore, path: str, query: str, purging_on: bool = False
) -> int:
    # the suffix of the raw path: x%2Fpurge is the id x/purge, never a purge of x
    purging = ex.command == "POST" and path.startswith(PREFIX + "/") and path.endswith("/purge")
    purging = purging and path != PREFIX + "/purge"
    raw = path.removesuffix("/purge") if purging else path  # POST only: GET ops/purge still reads
    doc_id = unquote(raw.removeprefix(PREFIX + "/")) if raw != PREFIX else None
    if doc_id == "":
        return ex._fail(404, "not_found")
    allowed = ("GET",) if doc_id is None else ("GET", "PUT", "DELETE")
    length = str(ex.headers.get("Content-Length", ""))
    seen: dict = {"bytes": int(length) if length.isascii() and length.isdigit() else 0}
    scope = "verify" if ex.command == "GET" and doc_id is not None else "write"
    if (denied := ex._write_denied("purge" if purging and purging_on else scope)) is not None:
        audit(ex, ex.command.lower(), "-", result="unauthorized" if denied == 401 else "forbidden")
        return denied  # credentials first: a stranger learns nothing
    if ex.command not in allowed and not purging:
        return ex._send(405, {"error": "method_not_allowed"}, {"Allow": ", ".join(allowed)})
    args = parse_qs(query)
    op = "dry_run" if args.get("dry_run", [""])[0].lower() in ("true", "1") else ex.command.lower()
    op = "purge" if purging else op
    try:
        if purging:
            return ex._send(*_purge(ex, store, str(doc_id), purging_on, seen))
        if doc_id is None:
            return ex._send(*_listing(store, args))
        if ex.command == "GET":
            if gone := purge.gone(store, doc_id):
                return ex._send(410, gone)
            state = store.get(doc_id)
            return ex._send(*((200, state) if state else (404, {"error": "not_found"})))
        return ex._send(*_write(ex, store, doc_id, args, seen))
    except Invalid as err:
        field = str(err)
        status, code = {"content_type": (415, "invalid"), "too_large": (413, "too_large")}.get(
            field, (422, "invalid")
        )
        result = code
        out = (status, code, "body" if field == "too_large" else field)
    except Rejected as err:
        result = err.error
        out = (err.status, err.error, err.field)
    except Exception:  # a bug is a 500 for the caller, but still leaves an audit line
        audit(ex, op, doc_id or "-", result="error", **seen)
        raise
    audit(ex, op, doc_id or "-", result=result, **seen)
    return ex._fail(*out)

"""Purge: destroy a withdrawn or superseded document for good (contract rev 8).

A journaled multi-step under the writer lock. A checkpoint follows each step, for kill tests:
1. ledger: the purge record is written first, as pending (purge_ledger.py)
2. manifest, commit, swap: the entry becomes a purge tombstone and the snapshot drops the id's
   spans and vectors, in one commit and one swap (store._commit)
3. blob: the text blob, no longer named by the manifest, is unlinked (Disk.gc)
4. vectors: vectors.npz keeps only the rows of live spans, so orphans go too
5. done: the record is marked done
A kill after any step is completed by replay() and settle() on the next start, before serving.

A record that never reached step 2 is pending: its id refuses PUTs, and a retry or a restart
checks it again, so it can never purge an edition that became current meanwhile.
A corpus id keeps its source .md under corpus.path, which the provider never writes: its text
reads hidden until the operator deletes the file. purges.json lives beside the ingest dir, so
restoring or wiping the dir keeps it. Only a lost ledger lets a purged corpus id seed again.
"""

import logging
import uuid
from typing import TYPE_CHECKING

from citemind.provider import purge_ledger as ledger
from citemind.provider.ingest_record import (
    TOMBSTONES_PER_DOCUMENT,
    Rejected,
    invalid,
    tomb_room,
    valid_id,
)
from citemind.provider.snapshot import NO_VECTORS, derive, embed_texts
from citemind.provider.store_disk import stamp
from citemind.provider.vector_cache import CachedEmbedder

if TYPE_CHECKING:
    from citemind.provider.store import DocumentStore

log = logging.getLogger("citemind.provider")
ZERO = dict.fromkeys(("index", "text", "vectors", "derived", "cache"), 0)

# what a purge tombstone keeps: dates and links, so the E17 chain still relinks around it
KEEP = (
    "revision", "effective_date", "superseded_by", "valid_until", "superseded_index_version",
    "supersedes", "keep_superseded", "withdrawn_at", "withdrawn_index_version",
)  # fmt: skip


def tombstone(entry: dict | None, rec: dict) -> dict:
    """Final, like a withdrawal. No text, no labels, no tags, no content or record hash."""
    at = rec["purged_at"]
    kept = {k: entry[k] for k in KEEP if entry and k in entry}
    first = {"revision": 0, "withdrawn_at": at, "withdrawn_index_version": rec["index_version"]}
    return first | kept | {
        "state": "withdrawn", "updated_at": at, "purged": True,
        "purge_id": rec["purge_id"], "purged_at": at,
    }  # fmt: skip


def _save(store: DocumentStore, purges: dict) -> None:
    try:
        ledger.save(store.disk.root, purges)
    except OSError:
        raise Rejected(503, "unavailable") from None


def _prune(store: DocumentStore) -> None:
    cache = store.embedder
    if isinstance(cache, CachedEmbedder) and not cache.save(embed_texts(store.snapshot.spans)):
        raise OSError("vector cache not pruned")


def _counts(store: DocumentStore, doc_id: str, entry: dict | None) -> dict[str, int]:
    snap = store.snapshot
    spans = sum(1 for s in snap.spans if s.doc_id == doc_id)
    vectors = snap.vector_count() - snap.vector_count({doc_id})
    blob = entry.get("blob") if entry else None
    cache, held = store.embedder, 0
    if isinstance(cache, CachedEmbedder):  # its own rows only: a text another id holds stays
        own = {cache.key(t) for t in embed_texts(s for s in snap.spans if s.doc_id == doc_id)}
        live = {cache.key(t) for t in embed_texts(s for s in snap.spans if s.doc_id != doc_id)}
        held = cache.held(own - live)
    return {
        "index": spans, "text": int(bool(blob) and (store.disk.blobs / blob).exists()),
        "vectors": vectors, "derived": vectors - spans,  # derived: the sub-spans of the text
        "cache": held,
    }  # fmt: skip


def _current(entry: dict | None) -> bool:
    return bool(entry) and entry["state"] == "indexed" and not entry.get("superseded_by")


def _committed(store: DocumentStore, rec: dict) -> bool:
    """Step 2 happened: from then on the purge only moves forward."""
    return (
        rec["done"]
        or rec.get("committed")
        or (store._manifest.get(rec["id"], {}).get("purge_id") == rec["purge_id"])
    )


def _check(store: DocumentStore, doc_id: str, req: dict) -> bool:
    """Rejected unless doc_id may be purged now. True when there was no record hash to check: a
    tombstone from before rev 8 accepts any well-formed hash (open question Q1)."""
    entry = store._manifest.get(doc_id)
    if _current(entry):
        raise Rejected(409, "current_edition")
    held = (entry or {}).get("record_sha256")
    unchecked = bool(entry) and entry["state"] == "withdrawn" and held is None
    if not unchecked and req["expected_record_sha256"] != (held or ledger.NO_RECORD):
        raise Rejected(409, "sha_mismatch")
    if not entry or entry["state"] != "withdrawn":
        tomb_room(store._manifest, {doc_id}, store.max_documents)
    return unchecked


def _source(store: DocumentStore, doc_id: str) -> bool:
    """The corpus file of a seeded id is still there."""
    return store.seed is not None and (store.seed / f"{doc_id}.md").is_file()


def _dry(req: dict, doc_id: str, state: str, counts: dict, editions: list[str]) -> dict:
    return {
        "purge_request_id": req["purge_request_id"], "id": doc_id, "state": state,
        "artifacts": [{"store": s, "count": counts[s]} for s in ledger.STORES[:4]],
        "editions": editions, "caches": [{"store": "query_cache", "count": counts["cache"]}],
        "backup_retention_days": 0,
    }  # fmt: skip


def blocked(store: DocumentStore, doc_id: str) -> None:
    """A PUT of an id with a purge record is 409 purged, also while the record is pending. A
    pending record whose id became current meanwhile does not block: it is dropped on retry."""
    rec = ledger.load(store.disk.root).get(doc_id)
    if rec and (_committed(store, rec) or not _current(store._manifest.get(doc_id))):
        raise Rejected(409, "purged")


def _repeat(purges: dict[str, dict], doc_id: str, req: dict) -> dict | None:
    """The record a retry answers with, or None. A purge_request_id is one request for good."""
    mark = ledger.fingerprint(doc_id, req)
    for rec in purges.values():
        if rec["purge_request_id"] == req["purge_request_id"]:
            if rec["fingerprint"] != mark:
                raise Rejected(409, "purge_conflict")
            return rec
    return purges.get(doc_id)  # a purged id stays purged: its receipt, whoever asks


def _finish(store: DocumentStore, purges: dict, rec: dict) -> None:
    """Steps 2 to 5. Each is safe to repeat, so a retry resumes where a failure stopped."""
    doc_id = rec["id"]
    if store._manifest.get(doc_id, {}).get("purge_id") != rec["purge_id"]:

        def edit(m: dict, version: str) -> None:
            if rec["index_version"] != version:  # another write landed since the journal
                rec["index_version"] = version
                _save(store, purges)  # before the rename, so a kill cannot leave the old one
            m[doc_id] = tombstone(m.get(doc_id), rec)

        store._commit(edit, {doc_id})
    if not rec.get("committed"):
        rec["committed"] = True
        _save(store, purges)
    store.disk.gc(store._manifest)
    store.checkpoint("blob")
    try:
        _prune(store)
    except OSError:
        raise Rejected(503, "unavailable") from None
    store.checkpoint("vectors")
    rec["done"] = True
    _save(store, purges)
    store.checkpoint("done")


def run(store: DocumentStore, doc_id: str, req: dict) -> tuple[dict, dict, str]:
    """(reply, audit counts, "applied" | "noop" | "valid") for a parsed request, or Rejected."""
    if not valid_id(doc_id) and doc_id not in store._manifest:  # corpus ids may be purged
        raise invalid("id")
    with store._writer():
        store._publish()
        purges = ledger.load(store.disk.root)
        rec = _repeat(purges, doc_id, req)
        if rec and _committed(store, rec):
            if req["dry_run"]:
                return _dry(req, doc_id, "withdrawn", ZERO, []), ZERO, "valid"
            if not rec["done"]:
                _finish(store, purges, rec)
            seen = rec["counts"] | {"sha_unchecked": rec.get("sha_unchecked", False)}
            return ledger.receipt(rec, _source(store, doc_id)), seen, "noop"
        try:  # new, or pending and never committed: check it again, whatever was checked before
            unchecked = _check(store, doc_id, req)
        except Rejected:
            if rec and not req["dry_run"]:  # the purge can no longer happen as journaled
                purges.pop(rec["id"])
                _save(store, purges)
            raise
        if rec and rec["purge_request_id"] != req["purge_request_id"]:  # pending, see above
            raise Rejected(409, "purge_conflict")  # a pending purge is its own request's to finish
        entry = store._manifest.get(doc_id)
        counts = _counts(store, doc_id, entry)
        seen = counts | {"sha_unchecked": unchecked}
        editions = [doc_id] if entry else []  # one id is one edition: a new revision replaces
        if req["dry_run"]:
            state = "withdrawn" if not entry or entry["state"] == "withdrawn" else "superseded"
            return _dry(req, doc_id, state, counts, editions), seen, "valid"
        if rec is None:
            snap = derive(store.snapshot, frozenset({doc_id}), [], NO_VECTORS, store.model)
            rec = {
                "id": doc_id, "purge_id": f"pg-{uuid.uuid4().hex[:16]}", "purged_at": stamp(),
                "index_version": snap.index_version, "fingerprint": ledger.fingerprint(doc_id, req),
                **{k: req[k] for k in ("purge_request_id", "reason", "audit_id", "approved_by")},
            }  # fmt: skip
        rec |= {"editions": editions, "counts": counts, "done": False, "sha_unchecked": unchecked}
        purges[doc_id] = rec
        _save(store, purges)
        store.checkpoint("ledger")
        _finish(store, purges, rec)
        return ledger.receipt(rec, _source(store, doc_id)), seen, "applied"


def gone(store: DocumentStore, doc_id: str) -> dict | None:
    """The 410 body for a purged id, None for any other."""
    entry = store._manifest.get(doc_id)
    if not (entry and entry.get("purged")):
        return None
    rec = ledger.load(store.disk.root).get(doc_id)
    if rec is None or rec["purge_id"] != entry["purge_id"]:  # the ledger was lost: the entry tells
        rec = {"id": doc_id, "index_version": entry["withdrawn_index_version"], "done": True}
        rec |= {k: entry[k] for k in ("purge_id", "purged_at")}
    return ledger.gone(rec, _source(store, doc_id))


def replay(store: DocumentStore, manifest: dict) -> dict:
    """At start, before anything is built: every id in the ledger is a purge tombstone again, also
    after manifest.json or the blobs were restored from a backup. Saves the manifest if it changed.
    A pending record that never committed and whose id is current now is dropped, never applied.
    """
    root = store.disk.root
    purges = ledger.load(root)
    stale = [
        r for r in purges.values() if manifest.get(r["id"], {}).get("purge_id") != r["purge_id"]
    ]
    manifest, changed = dict(manifest), False
    for rec in stale:
        if not (rec["done"] or rec.get("committed")) and _current(manifest.get(rec["id"])):
            log.warning("purge_dropped id=%s: never committed, now a current edition", rec["id"])
            del purges[rec["id"]]
            ledger.save(root, purges)
        else:
            manifest[rec["id"]] = tombstone(manifest.get(rec["id"]), rec)
            changed = True
    if changed:
        store.disk.save(manifest)
    cap = TOMBSTONES_PER_DOCUMENT * store.max_documents
    tombs = sum(1 for e in manifest.values() if e["state"] == "withdrawn")
    if purges and tombs > cap:  # all kept: a tombstone is final, never dropped to fit
        log.warning("tombstones over the cap after replay: %d > %d", tombs, cap)
    return manifest


def settle(store: DocumentStore) -> None:
    """At start, once the snapshot is built: unlink unnamed blobs, prune vectors.npz of every
    purged text (a restored cache too) and mark pending records done."""
    store.disk.gc(store._manifest)
    purges = ledger.load(store.disk.root)
    if not purges:
        return
    _prune(store)  # a cache that cannot be pruned refuses the start: it would keep purged vectors
    if not all(r["done"] for r in purges.values()):
        ledger.save(store.disk.root, {i: r | {"done": True} for i, r in purges.items()})

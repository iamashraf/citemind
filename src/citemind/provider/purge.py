"""Purge: destroy a withdrawn or superseded document for good (contract rev 8).

A journaled multi-step under the writer lock. A checkpoint follows each step, for kill tests:
1. ledger: the purge record is written first, as pending (purge_ledger.py)
2. manifest, commit, swap: the entry becomes a purge tombstone and the snapshot drops the id's
   spans and vectors, in one commit and one swap (store._commit)
3. blob: the text blob, no longer named by the manifest, is unlinked (Disk.gc)
4. vectors: vectors.npz keeps only the rows of live spans, so orphans go too
5. done: the record is marked done
A kill after any step is completed by replay() and settle() on the next start, before serving.
"""

import uuid
from typing import TYPE_CHECKING

from citemind.provider import purge_ledger as ledger
from citemind.provider.ingest_record import Rejected, invalid, tomb_room, valid_id
from citemind.provider.snapshot import NO_VECTORS, derive, embed_texts
from citemind.provider.store_disk import Disk, stamp
from citemind.provider.vector_cache import CachedEmbedder

if TYPE_CHECKING:
    from citemind.provider.store import DocumentStore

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
    cache, live = store.embedder, (s for s in snap.spans if s.doc_id != doc_id)
    return {
        "index": spans, "text": int(bool(blob) and (store.disk.blobs / blob).exists()),
        "vectors": vectors, "derived": vectors - spans,  # derived: the sub-spans of the text
        "cache": cache.stale(embed_texts(live)) if isinstance(cache, CachedEmbedder) else 0,
    }  # fmt: skip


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
            rec["index_version"] = version  # another write may have landed since the journal
            m[doc_id] = tombstone(m.get(doc_id), rec)

        store._commit(edit, {doc_id})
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
    """(reply, counts, "applied" | "noop" | "valid") for a parsed request, or Rejected."""
    if not valid_id(doc_id) and doc_id not in store._manifest:  # corpus ids may be purged
        raise invalid("id")
    with store._writer():
        store._publish()
        purges = ledger.load(store.disk.root)
        if rec := _repeat(purges, doc_id, req):
            if not rec["done"] and not req["dry_run"]:
                _finish(store, purges, rec)
            return ledger.receipt(rec), rec["counts"], "noop"
        entry = store._manifest.get(doc_id)
        if entry and entry["state"] == "indexed" and not entry.get("superseded_by"):
            raise Rejected(409, "current_edition")
        if req["expected_record_sha256"] != (entry or {}).get("record_sha256", ledger.NO_RECORD):
            raise Rejected(409, "sha_mismatch")
        if not entry or entry["state"] != "withdrawn":
            tomb_room(store._manifest, {doc_id}, store.max_documents)
        counts = _counts(store, doc_id, entry)
        editions = [doc_id] if entry else []  # one id is one edition: a new revision replaces
        if req["dry_run"]:
            state = "withdrawn" if not entry or entry["state"] == "withdrawn" else "superseded"
            return {
                "purge_request_id": req["purge_request_id"], "id": doc_id, "state": state,
                "artifacts": [{"store": s, "count": counts[s]} for s in ledger.STORES[:4]],
                "editions": editions, "caches": [{"store": "cache", "count": counts["cache"]}],
                "backup_retention_days": 0,
            }, counts, "valid"  # fmt: skip
        snap = derive(store.snapshot, frozenset({doc_id}), [], NO_VECTORS, store.model)
        rec = {
            "id": doc_id, "purge_id": f"pg-{uuid.uuid4().hex[:16]}", "purged_at": stamp(),
            "index_version": snap.index_version, "fingerprint": ledger.fingerprint(doc_id, req),
            "editions": editions, "counts": counts, "done": False,
            **{k: req[k] for k in ("purge_request_id", "reason", "audit_id", "approved_by")},
        }  # fmt: skip
        purges[doc_id] = rec
        _save(store, purges)
        store.checkpoint("ledger")
        _finish(store, purges, rec)
        return ledger.receipt(rec), counts, "applied"


def gone(store: DocumentStore, doc_id: str) -> dict | None:
    """The 410 body for a purged id, None for any other."""
    entry = store._manifest.get(doc_id)
    if not (entry and entry.get("purged")):
        return None
    rec = ledger.load(store.disk.root).get(doc_id)
    if rec is None or rec["purge_id"] != entry["purge_id"]:  # the ledger was lost: the entry tells
        rec = {"id": doc_id, "index_version": entry["withdrawn_index_version"], "done": True}
        rec |= {k: entry[k] for k in ("purge_id", "purged_at")}
    return ledger.gone(rec)


def replay(disk: Disk, manifest: dict) -> dict:
    """At start, before anything is built: every id in the ledger is a purge tombstone again, also
    after manifest.json or the blobs were restored from a backup. Saves the manifest if it changed.
    """
    purges = ledger.load(disk.root)
    stale = [
        r for r in purges.values() if manifest.get(r["id"], {}).get("purge_id") != r["purge_id"]
    ]
    if not stale:
        return manifest
    manifest = dict(manifest)
    for rec in stale:
        manifest[rec["id"]] = tombstone(manifest.get(rec["id"]), rec)
    disk.save(manifest)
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

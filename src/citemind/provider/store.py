"""DocumentStore: the ingest write path. One writer at a time, one snapshot swap per write.

Disk layout and the commit rule are in store_disk.py. The embedder runs outside the writer lock,
only for spans that changed. A new Snapshot is built beside the live one and swapped by one
assignment, so a reader sees one revision of a document, never two.
"""

import logging
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import httpx

from citemind.llm import Embedder
from citemind.provider import purge
from citemind.provider.ingest_record import (
    VECTORS_PER_SPAN,
    Rejected,
    invalid,
    max_body_bytes,
    max_spans,
    parse_put,
    record_sha256,
    room,
    room_for,
    to_record,
    tomb_room,
    valid_id,
)
from citemind.provider.retain import apply, new_entry, verdict
from citemind.provider.retain import plan as retain_plan
from citemind.provider.snapshot import (
    NO_VECTORS,
    Snapshot,
    Vectors,
    derive,
    embed_document,
    embed_texts,
    snapshot_of,
)
from citemind.provider.spans import Span, split_spans
from citemind.provider.store_disk import BLOB_KEYS, Disk, indexed, stamp, tombstone

log = logging.getLogger("citemind.provider")
WAIT_S = 10.0  # how long a write waits for the lock before 503 busy
EMBED_TIMEOUT_S = 30.0  # one deadline for all the embedding of one PUT
WRITE_EMBEDS = 2  # PUTs that may embed at once: their own slots, never the ground path's
PAGE = 100
REASONS = ("withdrawn", "unrouted")


class DocumentStore:
    def __init__(
        self,
        root: Path,
        embedder: Embedder,
        seed: Path | None = None,
        allowed_labels: frozenset[str] | None = None,
        max_document_bytes: int = 262_144,
        max_documents: int = 1000,
        wait: float = WAIT_S,
        max_total_spans: int = 20_000,
        max_total_vectors: int = 80_000,
    ):
        self.embedder, self.seed, self.allowed = embedder, seed, allowed_labels
        self.model = embedder.model  # a delete needs no embedder, only the model name
        self.disk = Disk(root, lambda step: self.checkpoint(step))
        self.max_bytes, self.max_documents, self.wait = max_document_bytes, max_documents, wait
        self.caps = (max_total_spans, max_total_vectors)
        self.max_spans = max_spans(max_document_bytes)  # published in capabilities
        self.on_change: Callable[[Snapshot], None] | None = None  # runs inside the writer lock
        self.checkpoint: Callable[[str], None] = lambda step: None  # a seam for kill tests
        self._view: tuple[dict[str, dict], Snapshot]  # (manifest, snapshot): one assignment
        self._published: Snapshot | None = None  # the snapshot on_change last accepted
        self._mutex = threading.Lock()
        self._embeds = threading.BoundedSemaphore(WRITE_EMBEDS)

    @property
    def snapshot(self) -> Snapshot:
        return self._view[1]

    @property
    def _manifest(self) -> dict[str, dict]:
        return self._view[0]

    @property
    def max_body(self) -> int:
        return max_body_bytes(self.max_bytes)

    def start(self) -> Snapshot:
        """Take the dir, seed once from the corpus, build the snapshot from the manifest."""
        manifest = self.disk.open()
        seeded, skipped = manifest is None, []
        if manifest is None:
            try:
                manifest, skipped = self.disk.seed(self.seed)
            except ValueError:  # no corpus dir: nothing was stored
                self.disk.close()
                raise
        manifest = purge.replay(self, manifest)  # a purge stays done, also after a restore
        try:
            live = ((i, e) for i, e in sorted(manifest.items()) if e["state"] == "indexed")
            records = [self.disk.record(i, e) for i, e in live]
        except ValueError, KeyError:
            raise ValueError("the ingest manifest or a stored document is unreadable") from None
        snap = snapshot_of(records, self.embedder, skipped, *self.caps)
        if seeded:
            for entry in manifest.values():
                if entry["state"] == "withdrawn":
                    entry["withdrawn_index_version"] = snap.index_version
            self.disk.save(manifest)
        self._view, self._published = (manifest, snap), snap
        purge.settle(self)
        return snap

    def close(self) -> None:
        self.disk.close()

    # -- reads ------------------------------------------------------------------------------

    @staticmethod
    def _state(doc_id: str, entry: dict, version: str) -> dict:
        shown = {k: v for k, v in entry.items() if k != "blob"}
        links = {"superseded_by": None, "valid_until": None} if entry["state"] == "indexed" else {}
        return {"id": doc_id, **links, **shown, "index_version": version}

    def get(self, doc_id: str) -> dict | None:
        manifest, snap = self._view  # read once: a write swaps both together
        entry = manifest.get(doc_id)
        return self._state(doc_id, entry, snap.index_version) if entry else None

    def list(
        self, cursor: str = "", state: str = "", since: datetime | None = None
    ) -> tuple[list[dict], str | None]:
        """Ids after cursor in order, optionally one state, or updated at or after since."""
        manifest, snap = self._view
        ids = sorted(
            i for i, e in manifest.items()
            if i > cursor
            and state in ("", e["state"])
            and (since is None or datetime.fromisoformat(e["updated_at"]) >= since)
        )  # fmt: skip
        page = ids[:PAGE]
        shown = [self._state(i, manifest[i], snap.index_version) for i in page]
        return shown, (page[-1] if len(ids) > PAGE else None)

    # -- writes -----------------------------------------------------------------------------

    @contextmanager
    def _writer(self) -> Iterator[None]:
        if not self._mutex.acquire(timeout=self.wait):
            raise Rejected(503, "busy")
        try:
            yield
        finally:
            self._mutex.release()

    def _current(self, doc_id: str, rec: dict, sha: str) -> dict | None:
        """The state to return for an exact repeat, None to apply, or Rejected (409)."""
        manifest, snap = self._view
        entry = manifest.get(doc_id)
        return self._state(doc_id, entry, snap.index_version) if verdict(entry, rec, sha) else None

    def _embed(self, doc_id: str, spans: list[Span]) -> Vectors:
        if not self._embeds.acquire(blocking=False):
            raise Rejected(503, "busy")  # ground keeps the embedder: writes wait their turn
        try:
            return embed_document(self.snapshot, doc_id, spans, self.embedder, EMBED_TIMEOUT_S)
        except httpx.HTTPError, OSError, TimeoutError:
            raise Rejected(503, "unavailable") from None  # the live snapshot is untouched
        finally:
            self._embeds.release()

    def put(self, doc_id: str, body: object, dry_run: bool = False) -> tuple[dict, str]:
        """Apply one edition: (state, "applied" | "noop" | "valid"), or raise Rejected.

        supersedes withdraws the named ids in the same commit, or with keep_superseded keeps them
        as superseded editions (retain.py). A dry run is a real scratch build (same embed slot,
        deadline, span cap, errors) that stores and swaps nothing.
        """
        purge.blocked(self, doc_id)  # a pending purge too, before any check of the body
        rec = parse_put(doc_id, body, self.allowed, self.max_bytes, self._manifest)
        sha = record_sha256(rec)
        if repeat := self._current(doc_id, rec, sha):  # no lock, no embed: a repeat is cheap
            if dry_run:
                return repeat, "valid"
            if self._published is not self.snapshot:  # an earlier on_change failed: retry it
                with self._writer():
                    self._publish()
            return repeat, "noop"
        plan = retain_plan(self._manifest, doc_id, rec)  # refuse before any embedding
        link = plan.link
        spans = split_spans(to_record(rec, *(plan.link or (None, None))))
        added = len(embed_texts(spans))
        if len(spans) > self.max_spans or added > VECTORS_PER_SPAN * self.max_spans:
            raise Rejected(413, "too_many_spans", "text")  # before any embedding
        room_for(self.snapshot, {doc_id, *plan.erase}, len(spans), added, self.caps)
        vectors = self._embed(doc_id, spans)
        with self._writer():
            if repeat := self._current(doc_id, rec, sha):
                if dry_run:
                    return repeat, "valid"
                self._publish()
                return repeat, "noop"
            if (plan := retain_plan(self._manifest, doc_id, rec)).link != link:
                raise Rejected(503, "busy")  # a naming record changed while this PUT embedded
            room(self._manifest, doc_id, list(plan.erase), self.max_documents)
            room_for(self.snapshot, {doc_id, *plan.erase}, len(spans), added, self.caps)  # M10
            until = rec["effective_date"]
            drop = frozenset({doc_id, *plan.erase})
            entry = new_entry(rec, sha)
            if dry_run:
                retire = plan.retiring(doc_id, until)
                snap = derive(self.snapshot, drop, spans, vectors, self.model, retire)
                now = entry | indexed(snap.index_version)
                return self._state(doc_id, now, snap.index_version), "valid"

            def edit(m: dict, version: str) -> None:
                apply(m, doc_id, entry | {"blob": f"{sha}.json"}, plan, until, stamp(), version)

            blob = (f"{sha}.json", {k: rec[k] for k in BLOB_KEYS})
            self._commit(edit, drop, spans, vectors, blob, plan.retiring(doc_id, until))
            if plan.withdrawn:
                log.info("retain_target_withdrawn id=%s count=%d", doc_id, plan.withdrawn)
            return self._now(doc_id), "applied"

    def withdraw(self, doc_id: str, reason: str = "withdrawn") -> tuple[dict, str]:
        """Unconditional, never checks a revision, safe to repeat. An unknown id gets a tombstone.

        reason withdrawn: final, any later PUT of the id is 409. reason unrouted: nothing is kept.
        """
        if reason not in REASONS:
            raise invalid("reason")
        if not valid_id(doc_id) and doc_id not in self._manifest:  # corpus ids may be withdrawn
            raise invalid("id")
        with self._writer():
            self._publish()
            entry = self._manifest.get(doc_id)
            if entry and entry["state"] == "withdrawn":
                return self._now(doc_id), "noop"
            gone = {"id": doc_id, "revision": 0, "state": "unrouted"}
            if reason == "withdrawn":
                tomb_room(self._manifest, {doc_id}, self.max_documents)

            def edit(m: dict, version: str) -> None:
                if reason == "unrouted":
                    m.pop(doc_id, None)
                else:
                    m[doc_id] = tombstone(entry, stamp(), version)

            if reason == "unrouted" and entry is None:
                return {**gone, "index_version": self.snapshot.index_version}, "noop"
            self._commit(edit, {doc_id})
            if reason == "unrouted":
                return {**gone, "index_version": self.snapshot.index_version}, "applied"
            return self._now(doc_id), "applied"

    def _now(self, doc_id: str) -> dict:
        manifest, snap = self._view
        return self._state(doc_id, manifest[doc_id], snap.index_version)

    def _publish(self) -> None:
        """Hand the live snapshot to on_change. Called under the writer lock."""
        if self.on_change and self._published is not self.snapshot:
            self.on_change(self.snapshot)
        self._published = self.snapshot

    def _commit(
        self,
        edit: Callable[[dict, str], None],
        drop: set[str] | frozenset[str],
        spans: Sequence[Span] = (),
        vectors: Vectors = NO_VECTORS,
        blob: tuple[str, dict] | None = None,
        retire: Mapping[str, tuple[str, str]] | None = None,
    ) -> None:
        """Called under the writer lock. Build beside, store, commit once, swap once."""
        snap = derive(self.snapshot, frozenset(drop), list(spans), vectors, self.model, retire)
        manifest = dict(self._manifest)
        edit(manifest, snap.index_version)
        try:
            if blob:
                self.disk.put_blob(*blob)
            self.disk.save(manifest)
        except OSError:  # before the rename: the old manifest and snapshot still stand
            if blob and blob[0] not in {e.get("blob") for e in self._manifest.values()}:
                self.disk.drop_blob(blob[0])
            raise Rejected(503, "unavailable") from None
        self.checkpoint("commit")  # from here the disk says new: never roll back
        self._view = (manifest, snap)  # the swap
        try:
            self._publish()
        except Exception as err:  # committed: a repeat of this write calls on_change again
            log.error("on_change failed: %s", type(err).__name__)
            raise Rejected(503, "unavailable") from None
        self.checkpoint("swap")
        self.disk.gc(manifest)

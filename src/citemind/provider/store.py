"""DocumentStore: the ingest write path. One writer at a time, one snapshot swap per write.

Disk layout and the commit rule are in store_disk.py. The embedder runs outside the writer lock,
only for spans that changed. A new Snapshot is built beside the live one and swapped by one
assignment, so a reader sees one revision of a document, never two.
"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from citemind.llm import Embedder
from citemind.provider.ingest_record import (
    Rejected,
    invalid,
    max_body_bytes,
    parse_put,
    record_sha256,
    to_record,
    valid_id,
)
from citemind.provider.snapshot import Snapshot, derive, embed_spans, snapshot_of
from citemind.provider.spans import Span, split_spans
from citemind.provider.store_disk import Disk, stamp

WAIT_S = 10.0  # how long a write waits for the lock before 503 busy
EMBED_TIMEOUT_S = 30.0
PAGE = 100
REASONS = ("withdrawn", "unrouted")
ENTRY_KEYS = ("revision", "content_sha256", "labels", "effective_date", "tags", "supersedes")
BLOB_KEYS = ("id", "text", "labels", "effective_date", "tags", "approved_by", "source")


def _tombstone(entry: dict | None, now: str, version: str) -> dict:
    """Final. An id that is already withdrawn keeps its first withdrawal."""
    if entry and entry["state"] == "withdrawn":
        return entry
    return {
        "revision": entry["revision"] if entry else 0, "state": "withdrawn",
        "withdrawn_at": now, "updated_at": now, "withdrawn_index_version": version,
    }  # fmt: skip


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
    ):
        self.embedder, self.seed, self.allowed = embedder, seed, allowed_labels
        self.model = embedder.model  # a delete needs no embedder, only the model name
        self.disk = Disk(root, lambda step: self.checkpoint(step))
        self.max_bytes, self.max_documents, self.wait = max_document_bytes, max_documents, wait
        self.snapshot: Snapshot  # set by start(), replaced by one assignment per write
        self.on_change: Callable[[Snapshot], None] | None = None  # runs inside the writer lock
        self.checkpoint: Callable[[str], None] = lambda step: None  # a seam for kill tests
        self._manifest: dict[str, dict] = {}  # replaced, never edited
        self._mutex = threading.Lock()

    @property
    def max_body(self) -> int:
        return max_body_bytes(self.max_bytes)

    def start(self) -> Snapshot:
        """Take the dir, seed once from the corpus, build the snapshot from the manifest."""
        manifest = self.disk.open()
        try:
            self._manifest = self.disk.seed(self.seed) if manifest is None else manifest
            records = [
                self.disk.record(i, e)
                for i, e in sorted(self._manifest.items())
                if e["state"] == "indexed"
            ]
        except ValueError, KeyError:
            raise ValueError("the ingest manifest or a stored document is unreadable") from None
        self.snapshot = snapshot_of(records, self.embedder)
        self.disk.gc(self._manifest)
        return self.snapshot

    def close(self) -> None:
        self.disk.close()

    # -- reads ------------------------------------------------------------------------------

    def _state(self, doc_id: str, entry: dict) -> dict:
        shown = {k: v for k, v in entry.items() if k != "blob"}
        return {"id": doc_id, **shown, "index_version": self.snapshot.index_version}

    def get(self, doc_id: str) -> dict | None:
        entry = self._manifest.get(doc_id)
        return self._state(doc_id, entry) if entry else None

    def list(
        self, cursor: str = "", state: str = "", since: datetime | None = None
    ) -> tuple[list[dict], str | None]:
        """Ids after cursor in order, optionally one state, or updated at or after since."""
        manifest = self._manifest
        ids = sorted(
            i for i, e in manifest.items()
            if i > cursor
            and state in ("", e["state"])
            and (since is None or datetime.fromisoformat(e["updated_at"]) >= since)
        )  # fmt: skip
        page = ids[:PAGE]
        return [self._state(i, manifest[i]) for i in page], (page[-1] if len(ids) > PAGE else None)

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
        entry = self._manifest.get(doc_id)
        if entry and entry["state"] == "withdrawn":
            raise Rejected(409, "withdrawn")  # a tombstone is final, whatever the revision
        if entry and rec["revision"] < entry["revision"]:
            raise Rejected(409, "stale_revision")
        if entry and rec["revision"] == entry["revision"]:
            if entry["record_sha256"] != sha:
                raise Rejected(409, "revision_conflict")
            return self._state(doc_id, entry)
        return None

    def _room(self, doc_id: str, old: list[str]) -> None:
        live = {i for i, e in self._manifest.items() if e["state"] == "indexed"}
        if len((live - set(old)) | {doc_id}) > self.max_documents:
            raise Rejected(413, "too_large", "documents")

    def _embed(self, doc_id: str, spans: list[Span]) -> np.ndarray:
        snap = self.snapshot
        known = {
            s.embed_text: snap.vectors[i] for i, s in enumerate(snap.spans) if s.doc_id == doc_id
        }
        try:
            return embed_spans(spans, self.embedder, known, EMBED_TIMEOUT_S)
        except httpx.HTTPError, OSError, TimeoutError:
            raise Rejected(503, "unavailable") from None  # the live snapshot is untouched

    def put(self, doc_id: str, body: object, dry_run: bool = False) -> tuple[dict, str]:
        """Apply one edition: (state, "applied" | "noop" | "valid"), or raise Rejected.

        supersedes withdraws the named ids in the same commit. A dry run runs every check and
        splits the spans, but does not embed and stores nothing.
        """
        rec = parse_put(doc_id, body, self.allowed, self.max_bytes)
        sha = record_sha256(rec)
        repeat = self._current(doc_id, rec, sha)  # no lock, no embed: a repeat is cheap
        spans = split_spans(to_record(rec))
        entry = {k: rec[k] for k in ENTRY_KEYS} | {"record_sha256": sha}
        if dry_run:
            self._room(doc_id, rec["supersedes"])
            return self._state(doc_id, entry), "valid"
        if repeat:
            return repeat, "noop"
        vectors = self._embed(doc_id, spans)
        old = rec["supersedes"]
        with self._writer():
            if repeat := self._current(doc_id, rec, sha):
                return repeat, "noop"
            self._room(doc_id, old)

            def edit(m: dict, version: str) -> None:
                now = stamp()
                for each in old:
                    m[each] = _tombstone(m.get(each), now, version)
                m[doc_id] = entry | {
                    "state": "indexed", "updated_at": now, "applied_index_version": version,
                    "blob": f"{sha}.json",
                }  # fmt: skip

            blob = (f"{sha}.json", {k: rec[k] for k in BLOB_KEYS})
            self._commit(edit, {doc_id, *old}, spans, vectors, blob)
            return self._state(doc_id, self._manifest[doc_id]), "applied"

    def withdraw(self, doc_id: str, reason: str = "withdrawn") -> tuple[dict, str]:
        """Unconditional, never checks a revision, safe to repeat. An unknown id gets a tombstone.

        reason withdrawn: final, any later PUT of the id is 409. reason unrouted: nothing is kept.
        """
        if reason not in REASONS:
            raise invalid("reason")
        if not valid_id(doc_id) and doc_id not in self._manifest:  # corpus ids may be withdrawn
            raise invalid("id")
        with self._writer():
            entry = self._manifest.get(doc_id)
            if entry and entry["state"] == "withdrawn":
                return self._state(doc_id, entry), "noop"
            gone = {"id": doc_id, "revision": 0, "state": "unrouted"}

            def edit(m: dict, version: str) -> None:
                if reason == "unrouted":
                    m.pop(doc_id, None)
                else:
                    m[doc_id] = _tombstone(entry, stamp(), version)

            if reason == "unrouted" and entry is None:
                return {**gone, "index_version": self.snapshot.index_version}, "noop"
            self._commit(edit, {doc_id})
            if reason == "unrouted":
                return {**gone, "index_version": self.snapshot.index_version}, "applied"
            return self._state(doc_id, self._manifest[doc_id]), "applied"

    def _commit(
        self,
        edit: Callable[[dict, str], None],
        drop: set[str],
        spans: list[Span] | None = None,
        vectors: np.ndarray | None = None,
        blob: tuple[str, dict] | None = None,
    ) -> None:
        """Called under the writer lock. Build beside, store, commit once, swap once."""
        rows = np.zeros((0, 0), np.float32) if vectors is None else vectors
        snap = derive(self.snapshot, frozenset(drop), spans or [], rows, self.model)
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
        self._manifest, self.snapshot = manifest, snap  # the swap
        if self.on_change:
            self.on_change(snap)
        self.checkpoint("swap")
        self.disk.gc(manifest)

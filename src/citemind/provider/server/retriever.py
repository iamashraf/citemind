"""Adapts a Snapshot and an Embedder to the server's Retriever."""

import httpx

from citemind.config import Scope
from citemind.llm import Embedder
from citemind.provider.scope import ScopeIndex
from citemind.provider.server.ground import DeadlineExceeded, Hit
from citemind.provider.snapshot import Snapshot
from citemind.provider.spans import evidence_id


class SnapshotRetriever:
    def __init__(
        self, snapshot: Snapshot, embedder: Embedder, name: str, scope: Scope | None = None
    ):
        self.snapshot, self.embedder, self.name = snapshot, embedder, name
        self.scope = ScopeIndex.build(snapshot.spans, scope) if scope else None

    @property
    def index_version(self) -> str:
        return self.snapshot.index_version

    @property
    def labels(self) -> frozenset[str]:
        return frozenset().union(*(s.labels for s in self.snapshot.spans))

    def search(self, query: str, labels: frozenset[str], k: int, timeout: float) -> list[Hit]:
        try:  # a stalled embedder must not hold a request slot past the deadline
            vector = self.embedder.embed([query], timeout=timeout)[0]
        except httpx.TimeoutException, TimeoutError:
            raise DeadlineExceeded from None
        return [
            Hit(
                id=evidence_id(s, self.name),
                text=s.text,
                document_id=s.doc_id,
                title=s.title,
                heading_path=" > ".join(s.heading_path),
                labels=tuple(sorted(s.labels)),
                effective_date=s.effective_date,
                superseded_by=s.superseded_by,
                score=score,
            )
            for s, score in self.snapshot.search(vector, labels, k)
        ]

"""Adapts a Snapshot and an Embedder to the server's Retriever."""

from citemind.llm import Embedder
from citemind.provider.server.ground import Hit
from citemind.provider.snapshot import Snapshot
from citemind.provider.spans import evidence_id


class SnapshotRetriever:
    def __init__(self, snapshot: Snapshot, embedder: Embedder, name: str):
        self.snapshot, self.embedder, self.name = snapshot, embedder, name

    @property
    def index_version(self) -> str:
        return self.snapshot.index_version

    @property
    def labels(self) -> frozenset[str]:
        return frozenset().union(*(s.labels for s in self.snapshot.spans))

    def search(self, query: str, labels: frozenset[str], k: int) -> list[Hit]:
        vector = self.embedder.embed([query])[0]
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

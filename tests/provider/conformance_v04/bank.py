"""The fixtures of the v0.4 cases: documents A, B and C, and a store with a ground helper."""

import hashlib
import time

from kit import rejected

from citemind.config import Limits, Provider
from citemind.provider.server.contract import GroundRequest
from citemind.provider.server.ground import ground
from citemind.provider.server.retriever import SnapshotRetriever

ALL = ("public", "verified")
A = "# Card fees\n\nThe late payment fee is £12.\n"
B = "# Card fees\n\nThe late payment fee is £15.\n"
C = "# Card fees\n\nThe late payment fee is £18.\n"
CFG = Provider(
    name="citemind", host="127.0.0.1", port=0, token_file="unused", allowed_san=["x"],  # noqa: S106
    min_score=0.0, low_confidence_score=None, limits=Limits(),
)  # fmt: skip


def body(text: str, effective_date: str, labels=ALL, **over) -> dict:
    sha = hashlib.sha256(text.encode()).hexdigest()
    return {
        "text": text, "labels": list(labels), "effective_date": effective_date,
        "content_sha256": sha, **over,
    }  # fmt: skip


def evidence(snapshot, embedder, query="late payment fee", labels=ALL, k=5, **view) -> list[dict]:
    request = GroundRequest(query, frozenset(labels), 2000, k, **view)
    retriever = SnapshotRetriever(snapshot, embedder, "citemind")
    return ground(retriever, request, CFG, time.monotonic() + 5)["evidence"]


class Bank:
    """A store that retains superseded editions, and what to ask it."""

    def __init__(self, store, embedder):
        self.store, self.embedder = store, embedder

    def put(self, doc_id, text, date, supersedes=None, keep=None, labels=ALL, **over):
        extra = {} if supersedes is None else {"supersedes": list(supersedes)}
        extra |= {} if keep is None else {"keep_superseded": keep}
        return self.store.put(doc_id, body(text, date, labels, **extra, **over))

    def retain(self, doc_id, text, date, supersedes, **over):
        return self.put(doc_id, text, date, supersedes, True, **over)

    def refuse(self, *args, **kw) -> tuple[int, str, str | None]:
        return rejected(lambda: self.put(*args, **kw))

    def linked(self, a_date="2025-01-01", b_date="2026-01-01") -> tuple[dict, dict]:
        """E-03: A, then a retain PUT of B that supersedes it."""
        return self.put("a", A, a_date)[0], self.retain("b", B, b_date, ["a"])[0]

    def ask(self, **view) -> list[dict]:
        return evidence(self.store.snapshot, self.embedder, **view)

    def docs(self, **view) -> list[str]:
        return sorted({e["document_id"] for e in self.ask(**view)})

"""SnapshotRetriever end to end over the real Snapshot, with a fake embedder."""

import json
import time

from citemind.provider.server.ground import ID_PATTERN
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.snapshot import build_snapshot


def test_verified_span_never_reaches_a_public_caller(serve, write_docs, doc, embedder):
    folder = write_docs(
        {
            "pub.md": doc("Fees", "late fee fee fee"),
            "ver.md": doc("Fees", "late fee SECRET-VERIFIED " * 4, audience="verified"),
            "mine.md": doc("Fees", "late fee SECRET-AGENT " * 4, extra="scope: bot1\n"),
            "none.md": "---\neffective_date: 2026-01-01\n---\n# Fees\n\nlate fee SECRET-NOLABEL\n",
        }
    )
    ret = SnapshotRetriever(build_snapshot(folder, embedder), embedder, "citemind")
    srv = serve({"min_score": 0.0, "low_confidence_score": None}, ret=ret)
    for k in (1, 5):
        status, _, body = srv.client.ground(query="late fee", labels=["public"], max_items=k)
        assert status == 200 and "SECRET" not in json.dumps(body)
        assert {e["document_id"] for e in body["evidence"]} == {"pub"}
    both = srv.client.ground(query="late fee", labels=["public", "verified"])[2]
    assert "SECRET-VERIFIED" in json.dumps(both)  # the control: it is served to who may read it


class StallingEmbedder:
    """Like httpx: sleeps up to the timeout it is given, then raises."""

    model = "fake-stall"

    def __init__(self, inner):
        self.inner, self.stall = inner, 0.0

    def embed(self, texts, timeout=None):
        if self.stall and timeout is not None:
            time.sleep(min(self.stall, timeout))
            if self.stall > timeout:
                raise TimeoutError
        return self.inner.embed(texts)


def test_stalled_embed_ends_at_the_deadline_and_frees_the_slot(serve, write_docs, doc, embedder):
    stalling = StallingEmbedder(embedder)
    snap = build_snapshot(write_docs({"a.md": doc()}), stalling)
    srv = serve(
        {"min_score": 0.0, "low_confidence_score": None},
        ret=SnapshotRetriever(snap, stalling, "citemind"),
        max_concurrency=1,
    )
    stalling.stall = 30.0
    for _ in range(2):  # the second would be 503 if the first still held the one slot
        start = time.monotonic()
        status, _, body = srv.client.ground(deadline_ms=200)
        assert (status, body["status"], body["reason"]) == (200, "none", "deadline")
        assert time.monotonic() - start < 2
    stalling.stall = 0.0
    assert srv.client.ground()[2]["status"] == "found"


def test_server_answers_from_a_real_snapshot(serve, write_docs, doc, embedder):
    folder = write_docs(
        {
            "cards/fees.md": doc("Card fees", "The late payment fee is 12 pounds."),
            "loans/rates.md": doc("Loan rates", "Rates depend on the term.", audience="verified"),
            "old.md": doc("Old fees", "late fee", extra="superseded_by: cards/fees\n"),
        }
    )
    retriever = SnapshotRetriever(build_snapshot(folder, embedder), embedder, "citemind")
    srv = serve({"min_score": 0.0, "low_confidence_score": None}, ret=retriever)
    body = srv.client.ground(query="late payment fee", labels=["public"])[2]
    assert body["status"] == "found" and body["index_version"] == retriever.index_version
    ids = [e["id"] for e in body["evidence"]]
    assert ids and all(ID_PATTERN.match(i) for i in ids)
    assert all(e["document_id"] == "cards/fees" for e in body["evidence"])  # no verified, no old
    assert srv.client.request("GET", "/v1/capabilities")[2]["labels"] == ["public", "verified"]

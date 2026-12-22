"""SnapshotRetriever end to end over the real Snapshot, with a fake embedder."""

from citemind.provider.server.ground import ID_PATTERN
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.snapshot import build_snapshot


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

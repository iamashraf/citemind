"""POST /v1/documents/{id}/purge over HTTP (contract rev 8): token scope, replies, audit."""

import pytest

from citemind.provider import purge_ledger
from citemind.provider.server import http as provider_http
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.store import DocumentStore

from .conftest import TOKEN

WRITE, PURGE = "w-token", "p-token"  # noqa: S105
CANARY = "zephyr-kestrel"
V1 = f"# Restart runbook\n\nStop the queue worker, then flush the {CANARY} buffer before restart.\n"
V2 = "# Restart runbook\n\nDrain the queue worker and wait for the health check before restart.\n"
PATH = "/v1/documents/runbook-v1"


@pytest.fixture
def ingest(serve, cfg, embedder, tmp_path, put_body):
    """ingest(purge_token=PURGE) -> server with runbook-v1 superseded and held by runbook-v2."""
    stores = []

    def start(purge_token=PURGE):
        store = DocumentStore(tmp_path / f"ing{len(stores)}", embedder)
        retriever = SnapshotRetriever(store.start(), embedder, cfg.name)
        stores.append(store)
        over = {"min_score": 0.05, "low_confidence_score": None}
        server = serve(over, retriever, store=store, write_token=WRITE, purge_token=purge_token)
        store.on_change = lambda snap: setattr(
            server, "retriever", SnapshotRetriever(snap, embedder, cfg.name)
        )
        store.put("runbook-v1", put_body(V1, effective_date="2026-01-01"))
        later = {"supersedes": ["runbook-v1"], "keep_superseded": True}
        store.put("runbook-v2", put_body(V2, effective_date="2026-02-01", **later))
        server.sha = store.get("runbook-v1")["record_sha256"]
        return server

    yield start
    for store in stores:
        store.close()


def body(server, **over) -> dict:
    fields = {"purge_request_id": "pr-0001-aa", "expected_record_sha256": server.sha}
    return fields | {"reason": "retention", "audit_id": "aud-1", "approved_by": "owner-1"} | over


def purge(server, token=PURGE, **over):
    return server.client.request("POST", PATH + "/purge", body(server, **over), token=token)


def ground_hits(server, **view) -> bool:
    status, _, reply = server.client.ground(query=CANARY, max_items=5, **view)
    assert status == 200
    return any(CANARY in e["text"] for e in reply["evidence"])


def test_the_purge_token_has_its_own_scope(ingest, put_body):
    server = ingest()
    client = server.client
    assert purge(server, token=WRITE)[2]["error"] == "forbidden"  # a leaked write token cannot
    assert purge(server, token=TOKEN)[0] == 401
    for method, path, payload in [
        ("PUT", PATH, put_body(V1)), ("DELETE", PATH, None), ("GET", "/v1/documents", None),
        ("POST", "/v1/ground", {"query": "x", "labels": ["public"], "deadline_ms": 1000}),
        ("GET", "/v1/capabilities", None),
    ]:  # fmt: skip
        status, _, reply = client.request(method, path, payload, token=PURGE)
        assert (status, reply["error"]) == (403, "forbidden"), path
    assert client.request("GET", PATH, token=PURGE)[0] == 200  # to verify
    assert client.request("GET", PATH, token=WRITE)[0] == 200
    assert purge(server)[0] == 200


def test_capabilities_declare_purge_and_without_it_the_route_is_unsupported(ingest):
    caps = ingest().client.request("GET", "/v1/capabilities")[2]
    assert caps["supports"]["purge"] is True
    assert (caps["limits"]["purge_complete_days"], caps["limits"]["backup_retention_days"]) == (
        0,
        0,
    )
    off = ingest(purge_token=None)
    assert "purge" not in off.client.request("GET", "/v1/capabilities")[2]["supports"]
    status, _, reply = purge(off, token=WRITE)
    assert (status, reply["error"]) == (422, "unsupported")


@pytest.mark.parametrize(
    ("field", "value"),
    [("purge_request_id", None), ("purge_request_id", "short"), ("purge_request_id", "a b c d e f"),
     ("expected_record_sha256", None), ("expected_record_sha256", "A" * 64), ("reason", None),
     ("reason", "tidy"), ("dry_run", None), ("dry_run", "yes"), ("audit_id", None),
     ("approved_by", None), ("approved_by", "x\nresult=ok"), ("approved_by", "a" * 129)],
)  # fmt: skip
def test_a_bad_field_is_422_with_its_name(ingest, field, value):
    server = ingest()
    status, _, reply = purge(server, **{field: value})
    assert (status, reply["error"], reply["field"]) == (422, "invalid", field)


def test_after_a_purge_get_is_410_list_marks_it_and_a_late_put_is_409(ingest, put_body):
    server = ingest()
    client = server.client
    for view in ({"include_superseded": True}, {"as_of": "2026-01-15"}):
        assert ground_hits(server, **view)
    status, _, dry = purge(server, dry_run=True)
    assert (
        status == 200
        and dry["editions"] == ["runbook-v1"]
        and ground_hits(server, include_superseded=True)
    )
    status, _, receipt = purge(server)
    assert status == 200 and set(receipt["stores"].values()) == {"erased"}
    assert purge(server)[2] == receipt
    assert purge(server, reason="legal")[2]["error"] == "purge_conflict"
    assert (
        purge(server, expected_record_sha256="0" * 64, purge_request_id="pr-0002-bb")[2] == receipt
    )
    status, _, gone = client.request("GET", PATH, token=PURGE)
    assert status == 410 and gone == {
        "error": "purged", "id": "runbook-v1", "purge_id": receipt["purge_id"],
        "purged_at": receipt["purged_at"], "index_version": receipt["index_version"],
        "stores": receipt["stores"],
    }  # fmt: skip
    listed = {
        d["id"]: d for d in client.request("GET", "/v1/documents", token=WRITE)[2]["documents"]
    }
    assert listed["runbook-v1"]["state"] == "withdrawn" and listed["runbook-v1"]["purged"] is True
    status, _, reply = client.request("PUT", PATH, put_body(V1), token=WRITE)
    assert (status, reply["error"]) == (409, "purged")
    assert client.request("DELETE", PATH, token=WRITE)[2]["state"] == "withdrawn"  # a no-op 200
    for view in ({}, {"include_superseded": True}, {"as_of": "2026-01-15"}):
        assert not ground_hits(server, **view)


def test_a_current_edition_and_a_wrong_sha_are_409(ingest):
    server = ingest()
    status, _, reply = server.client.request(
        "POST", "/v1/documents/runbook-v2/purge", body(server, expected_record_sha256="0" * 64),
        token=PURGE,
    )  # fmt: skip
    assert (status, reply["error"]) == (409, "current_edition")
    assert purge(server, expected_record_sha256="e" * 64)[2]["error"] == "sha_mismatch"


def test_the_audit_line_has_ids_and_counts_never_text_or_hashes(ingest, log_lines):
    server = ingest()
    sha = server.store.get("runbook-v1")["record_sha256"]
    purge(server, reason="erasure")
    lines = [line for line in log_lines() if "audit op=purge" in line]
    assert len(lines) == 1
    line = lines[0]
    for part in ("id=runbook-v1", "audit_id=aud-1", "approved_by=owner-1", "reason=erasure",
                 "purge_request_id=pr-0001-aa", "result=applied", "text=1", "index="):  # fmt: skip
        assert part in line
    assert CANARY not in line and sha[:12] not in line and "sha=-" in line


def test_a_corpus_id_named_purge_is_still_read(ingest):
    server = ingest()
    assert server.client.request("GET", "/v1/documents/ops/purge", token=WRITE)[0] == 404


def test_start_refuses_a_shared_purge_token_or_purge_without_ingest(cfg, retriever, make_store):
    store = make_store()
    for token in (TOKEN, WRITE):
        with pytest.raises(ValueError, match="must differ"):
            provider_http.make_server(cfg, retriever, TOKEN, None, store, WRITE, purge_token=token)
    with pytest.raises(ValueError, match="needs ingest"):
        provider_http.make_server(cfg, retriever, TOKEN, purge_token=PURGE)
    assert purge_ledger.MAX_BODY > 0


def test_an_encoded_slash_never_purges(ingest):
    server = ingest()
    for token in (PURGE, WRITE):
        status = server.client.request("POST", PATH + "%2Fpurge", body(server), token=token)[0]
        assert status in (403, 405)
    assert server.client.request("GET", PATH, token=WRITE)[0] == 200


def test_a_seeded_id_answers_202_and_logs_sha_unchecked(serve, cfg, embedder, tmp_path, log_lines):
    corpus = tmp_path / "corpus" / "ops"
    corpus.mkdir(parents=True)
    head = "---\naudience: public\neffective_date: 2026-01-01\n"
    (corpus / "old.md").write_text(head + "superseded_by: ops/new\n---\n# Runbook\n\nOld.\n")
    (corpus / "new.md").write_text(head + "---\n# Runbook\n\nNew.\n")
    store = DocumentStore(tmp_path / "ing", embedder, seed=tmp_path / "corpus")
    retriever = SnapshotRetriever(store.start(), embedder, cfg.name)
    try:
        server = serve(
            {"min_score": 0.05}, retriever, store=store, write_token=WRITE, purge_token=PURGE
        )
        server.sha = "b" * 64
        status, _, reply = server.client.request(
            "POST", "/v1/documents/ops/old/purge", body(server), token=PURGE
        )
        assert status == 202 and reply["stores"]["text"] == "hidden"
        assert any("sha_unchecked=True" in line for line in log_lines() if "op=purge" in line)
    finally:
        store.close()

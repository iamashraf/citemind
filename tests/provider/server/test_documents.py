"""/v1/documents over HTTP: I1 credentials, I3 withdraw, I5 limits, I8 audit, connection cap."""

import contextlib
import logging
import socket
import time
from datetime import UTC, datetime, timedelta, timezone

import pytest

from citemind.config import load_config
from citemind.provider.server import http as provider_http
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.store import DocumentStore

from .conftest import TOKEN

WRITE = "w-token"  # noqa: S105
FEE = "# Card fees\n\nThe late payment fee is £12.\n"
LIMITS = {"max_document_bytes": 1000}


@pytest.fixture
def ingest(serve, cfg, embedder, tmp_path):
    """ingest(**kw) -> server with ingest on, a real store and a retriever swapped on change."""
    stores = []

    def start(allowed=None, **limits):
        store = DocumentStore(tmp_path / "ing", embedder, allowed_labels=allowed, **LIMITS)
        retriever = SnapshotRetriever(store.start(), embedder, cfg.name)
        stores.append(store)
        over = {"min_score": 0.05, "low_confidence_score": None}
        server = serve(over | {"ingest_labels": allowed and sorted(allowed)}, retriever,
                       store=store, write_token=WRITE, **LIMITS, **limits)  # fmt: skip
        store.on_change = lambda snap: setattr(
            server, "retriever", SnapshotRetriever(snap, embedder, cfg.name)
        )
        return server

    yield start
    for store in stores:
        store.close()


def put(server, doc_id, put_body, text=FEE, **over):
    body = put_body(text, **over)
    return server.client.request("PUT", f"/v1/documents/{doc_id}", body, token=WRITE)


def test_ingest_off_the_routes_do_not_exist(serve):
    server = serve()
    for method, path in [
        ("PUT", "/v1/documents/a"),
        ("GET", "/v1/documents"),
        ("DELETE", "/v1/documents/a"),
    ]:
        assert server.client.request(method, path, token=WRITE)[0] == 404
        assert server.client.request(method, path)[0] == 404
    caps = server.client.request("GET", "/v1/capabilities")[2]
    assert "ingest" not in caps["supports"] and "max_document_bytes" not in caps["limits"]


def test_i1_credentials_are_separate(ingest, put_body):
    server = ingest()
    client = server.client
    for method, path in [("PUT", "/v1/documents/fees"), ("GET", "/v1/documents/fees"),
                         ("DELETE", "/v1/documents/fees"), ("GET", "/v1/documents")]:  # fmt: skip
        body = put_body() if method == "PUT" else None
        assert client.request(method, path, body, token=TOKEN)[0] == 401  # the read token
        assert client.request(method, path, body, token=None)[0] == 401
    ground = {"query": "fee", "labels": ["public"], "deadline_ms": 1000}
    assert client.request("POST", "/v1/ground", ground, token=WRITE)[0] == 401
    assert client.request("GET", "/v1/capabilities", token=WRITE)[0] == 401


def test_i1_refusals_at_start(cfg, retriever, make_store):
    store = make_store()
    for token, why in ((TOKEN, "must differ"), ("", "needs both")):
        with pytest.raises(ValueError, match=why):
            provider_http.make_server(cfg, retriever, TOKEN, None, store, token)
    with pytest.raises(ValueError, match="needs both"):
        provider_http.make_server(cfg, retriever, TOKEN, None, None, WRITE)


def test_capabilities_publish_ingest_and_follow_the_index(ingest, put_body):
    server = ingest(allowed=frozenset({"public", "verified"}))
    caps = server.client.request("GET", "/v1/capabilities")[2]
    assert caps["supports"]["ingest"] is True and caps["supports"]["ingest_async"] is False
    assert caps["limits"]["max_document_bytes"] == LIMITS["max_document_bytes"]
    assert caps["limits"]["max_ingest_body_bytes"] == 6 * 1000 + 16 * 1024
    assert caps["limits"]["document_id_pattern"] and "readme" in caps["limits"]["reserved_ids"]
    assert caps["ingest_labels"] == ["public", "verified"] and caps["limits"]["max_documents"]
    assert caps["limits"]["max_total_spans"] == 20_000
    assert caps["limits"]["max_tombstones"] == 10 * caps["limits"]["max_documents"]
    status, _, state = put(server, "fees", put_body)
    assert status == 200 and state["state"] == "indexed"
    after = server.client.request("GET", "/v1/capabilities")[2]
    assert after["index_version"] == state["index_version"] != caps["index_version"]
    assert after["labels"] == ["public", "verified"]


def test_put_ground_withdraw_ground(ingest, put_body):
    server = ingest()
    ground = {"query": "late payment fee", "labels": ["public", "verified"], "deadline_ms": 2000}
    assert server.client.request("POST", "/v1/ground", ground)[2]["status"] == "none"
    _, _, state = put(server, "fees", put_body)
    reply = server.client.request("POST", "/v1/ground", ground)[2]
    assert reply["status"] == "found" and reply["index_version"] == state["index_version"]
    assert reply["evidence"][0]["document_id"] == "fees"
    status, _, gone = server.client.request("DELETE", "/v1/documents/fees", token=WRITE)
    assert status == 200 and gone["state"] == "withdrawn"
    after = server.client.request("POST", "/v1/ground", ground)[2]  # the very next request
    assert after["status"] == "none" and after["index_version"] == gone["withdrawn_index_version"]
    assert after["index_version"] != state["index_version"]
    assert put(server, "fees", put_body, revision=9)[2]["error"] == "withdrawn"


def test_repeat_put_keeps_the_index_version_and_conflicts_are_409(ingest, put_body):
    server = ingest()
    first = put(server, "fees", put_body, revision=2)[2]
    again = put(server, "fees", put_body, revision=2)
    assert again[0] == 200 and again[2]["index_version"] == first["index_version"]
    status, _, body = put(server, "fees", put_body, revision=1)
    assert (status, body["error"]) == (409, "stale_revision")
    assert put(server, "fees", put_body, FEE.replace("12", "13"), revision=2)[2]["error"] == (
        "revision_conflict"
    )
    got = server.client.request("GET", "/v1/documents/fees", token=WRITE)[2]
    assert got["revision"] == 2 and "text" not in got


def test_deployed_config_restricts_ingest_labels(ingest, put_body):
    cfg = load_config()  # the shipped config.yaml, not a test double
    p = cfg.provider
    assert p.calibrated_model == cfg.rag.embedding_model
    assert p.ingest_labels == ["public", "verified"]
    server = ingest(allowed=frozenset(p.ingest_labels))
    status, _, body = put(server, "fees", put_body, labels=["public", "staff"])
    assert (status, body["error"]) == (403, "label_not_allowed")


def test_refusals_carry_the_error_schema(ingest, put_body):
    server = ingest(allowed=frozenset({"public", "verified"}))
    status, _, body = put(server, "Bad_Id", put_body)
    assert (status, body["error"], body["field"]) == (422, "invalid", "id")
    status, _, body = put(server, "fees", put_body, labels=["secret"])
    assert (status, body["error"], body["field"]) == (403, "label_not_allowed", "labels")
    status, _, body = put(server, "fees", put_body, content_sha256="0" * 64)
    assert (status, body["error"]) == (422, "sha_mismatch")
    assert server.client.request("GET", "/v1/documents/none", token=WRITE)[0] == 404
    assert server.client.request("PATCH", "/v1/documents/fees", token=WRITE)[0] == 405
    assert server.client.request("DELETE", "/v1/documents", token=WRITE)[0] == 405
    assert server.client.request("PUT", "/v1/documents/fees", raw=b"{", token=WRITE)[0] == 422
    odd = {"Content-Type": "text/plain"}
    assert server.client.request("PUT", "/v1/documents/fees", {}, odd, token=WRITE)[0] == 415


def test_body_limits_are_per_route(ingest, put_body):
    server = ingest()
    big = "# Big\n\n" + "x" * 900 + "\n"
    pad = {"approved_by": "a" * 250, "source": "s" * 250}
    assert put(server, "big", put_body, big, **pad)[0] == 200
    at_limit = "# T\n\n" + "x" * 994 + "\n"  # exactly max_document_bytes
    assert len(at_limit) == 1000 and put(server, "edge", put_body, at_limit)[0] == 200
    status, _, body = put(server, "over", put_body, at_limit + "x")
    assert (status, body["error"], body["field"]) == (413, "too_large", "text")
    huge = server.client.request(
        "PUT", "/v1/documents/huge", raw=b"x" * (6000 + 16384 + 1), token=WRITE
    )
    assert (huge[0], huge[2]["error"]) == (413, "too_large")
    # 20 KB is under the document route limit and over the ground limit (16 KiB)
    body = {"query": "q", "labels": ["public"], "deadline_ms": 900, "junk": "j" * 20_000}
    assert server.client.request("POST", "/v1/ground", body)[0] == 413
    junk = put_body(at_limit) | {"junk": "j" * 20_000}
    assert server.client.request("PUT", "/v1/documents/junky", junk, token=WRITE)[0] == 200


def test_dry_run_stores_nothing(ingest, put_body):
    server = ingest()
    before = server.client.request("GET", "/v1/capabilities")[2]["index_version"]
    status, _, body = server.client.request(
        "PUT", "/v1/documents/fees?dry_run=true", put_body(), token=WRITE
    )
    assert status == 200 and body["valid"] is True
    assert body["index_version"] != before  # the would-be version, not the live one
    assert server.client.request("GET", "/v1/capabilities")[2]["index_version"] == before
    assert server.client.request("GET", "/v1/documents/fees", token=WRITE)[0] == 404
    bad = put_body(labels=[])
    assert (
        server.client.request("PUT", "/v1/documents/fees?dry_run=true", bad, token=WRITE)[0] == 422
    )


def test_listing_filters_and_never_holds_text(ingest, put_body):
    server = ingest()
    put(server, "a-doc", put_body, "# A\n\nAlpha body.\n")
    put(server, "b-doc", put_body, "# B\n\nBeta body.\n")
    server.client.request("DELETE", "/v1/documents/b-doc", token=WRITE)
    status, _, listing = server.client.request("GET", "/v1/documents", token=WRITE)
    assert status == 200 and [d["id"] for d in listing["documents"]] == ["a-doc", "b-doc"]
    assert "body" not in str(listing)
    path = "/v1/documents?state=withdrawn"
    assert [d["id"] for d in server.client.request("GET", path, token=WRITE)[2]["documents"]] == [
        "b-doc"
    ]
    assert server.client.request("GET", "/v1/documents?state=bogus", token=WRITE)[0] == 422
    assert (
        server.client.request(
            "GET", "/v1/documents?updated_since=2026-01-01T00:00:00", token=WRITE
        )[0]
        == 422
    )
    # the same instant written in a zone far east: compared as times, not as strings
    east = timezone(timedelta(hours=14))
    since = (datetime.now(UTC) - timedelta(minutes=5)).astimezone(east).isoformat()
    got = server.client.request("GET", "/v1/documents", token=WRITE)  # warm
    path = "/v1/documents?updated_since=" + since.replace("+", "%2B")
    assert len(server.client.request("GET", path, token=WRITE)[2]["documents"]) == 2 and got


def test_audit_line_per_write_and_never_text_or_labels(ingest, put_body, caplog):
    caplog.set_level(logging.INFO, logger="citemind.provider")
    server = ingest()
    put(server, "fees", put_body, labels=["public", "secret-label"])
    server.client.request("DELETE", "/v1/documents/fees", token=WRITE)
    put(server, "fees", put_body)  # a refusal is audited too
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("audit")]
    assert [x.split()[1] for x in lines] == ["op=put", "op=delete", "op=put"]
    assert "result=applied" in lines[0] and "labels=2" in lines[0] and "id=fees" in lines[0]
    assert "result=withdrawn" in lines[2]
    everything = " ".join(r.getMessage() for r in caplog.records)
    for secret in ("late payment", "secret-label", "£12", WRITE):
        assert secret not in everything


def silent(port: int) -> socket.socket:
    return socket.create_connection(("127.0.0.1", port), timeout=5)


def test_connection_cap_sheds_a_slow_client_flood_and_recovers(serve, monkeypatch):
    monkeypatch.setattr(provider_http.Handler, "timeout", 0.6)
    server = serve(max_connections=2)
    held = [silent(server.server_port), silent(server.server_port)]  # send nothing
    time.sleep(0.1)
    extra = silent(server.server_port)
    extra.sendall(b"GET /healthz HTTP/1.1\r\n\r\n")
    extra.settimeout(3)
    with contextlib.suppress(ConnectionResetError):  # closed at accept: no answer, no thread
        assert extra.recv(100) == b""
    extra.close()
    for _ in range(30):  # the slow clients time out and free their slots
        with contextlib.suppress(OSError):
            if server.client.request("GET", "/healthz")[0] == 200:
                break
        time.sleep(0.1)
    else:
        pytest.fail("the server never recovered")
    for sock in held:
        sock.close()

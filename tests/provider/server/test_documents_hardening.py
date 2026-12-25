"""/v1/documents edge cases: refusals, audit of denials, keep-alive, connection guards."""

import contextlib
import logging
import socket
import time

import pytest

from citemind.provider.server import guard
from citemind.provider.server import http as provider_http
from citemind.provider.server.retriever import SnapshotRetriever

WRITE = "w-token"  # noqa: S105


@pytest.fixture
def server(serve, cfg, embedder, make_store):
    store = make_store(max_document_bytes=1000)
    retriever = SnapshotRetriever(store.snapshot, embedder, cfg.name)
    over = {"min_score": 0.05, "low_confidence_score": None}
    return serve(over, retriever, store=store, write_token=WRITE, max_document_bytes=1000)


def raw(port: int, data: bytes, wait: float = 3.0) -> bytes:
    """Send bytes, read until the server closes or goes quiet."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=wait)
    sock.sendall(data)
    out = b""
    with contextlib.suppress(OSError):
        while chunk := sock.recv(4096):
            out += chunk
    sock.close()
    return out


def test_a_deeply_nested_body_is_a_422_not_a_500(server):
    deep = "[" * 10_000 + "]" * 10_000
    status, _, body = server.client.request("PUT", "/v1/documents/fees", token=WRITE, raw=deep)
    assert (status, body["error"]) == (422, "invalid")


@pytest.mark.parametrize("flag", ["True", "yes", "TRUE0"])
def test_a_dry_run_flag_that_is_not_true_or_false_is_422_and_stores_nothing(server, put_body, flag):
    path = f"/v1/documents/fees?dry_run={flag}"
    status, _, body = server.client.request("PUT", path, put_body(), token=WRITE)
    if flag == "True":  # case-insensitive true is a dry run
        assert status == 200 and body["valid"] is True
    else:
        assert (status, body["field"]) == (422, "dry_run")
    assert server.client.request("GET", "/v1/documents/fees", token=WRITE)[0] == 404


def test_credentials_come_before_the_method_and_a_denial_is_audited(server, caplog):
    caplog.set_level(logging.INFO, logger="citemind.provider")
    assert server.client.request("PATCH", "/v1/documents/fees", token=None)[0] == 401
    assert server.client.request("PATCH", "/v1/capabilities", token=None)[0] == 401
    status, headers, _ = server.client.request("PATCH", "/v1/documents/fees", token=WRITE)
    assert status == 405 and "PUT" in headers["Allow"]
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("audit")]
    assert any("result=unauthorized" in x for x in lines)


def test_a_refusal_before_the_body_is_read_closes_the_connection(server):
    body = b'{"x": 1}'
    head = (
        f"PUT /v1/documents/fees HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer wrong\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode()
    reply = raw(server.server_port, head + body).lower()
    assert b" 401 " in reply.split(b"\r\n")[0] and b"connection: close" in reply


def test_a_body_that_never_arrives_is_a_408(server, monkeypatch):
    monkeypatch.setattr(provider_http.Handler, "timeout", 0.4)
    head = (
        f"PUT /v1/documents/fees HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {WRITE}\r\n"
        "Content-Type: application/json\r\nContent-Length: 500\r\n\r\n{}"
    ).encode()
    assert b" 408 " in raw(server.server_port, head).split(b"\r\n")[0]


def test_m4_a_peer_that_trickles_one_byte_at_a_time_is_cut(server, monkeypatch):
    monkeypatch.setattr(guard, "FIRST_READ_S", 0.5)
    sock = socket.create_connection(("127.0.0.1", server.server_port), timeout=3)
    start = time.monotonic()
    with contextlib.suppress(OSError):
        for byte in b"GET /healthz HTTP/1.1":  # each pause is under the per-recv timeout
            sock.sendall(bytes([byte]))
            time.sleep(0.1)
    with contextlib.suppress(OSError):
        assert sock.recv(10) == b""
    sock.close()
    assert time.monotonic() - start < 2.5


def test_m4_one_peer_cannot_hold_every_connection_slot(serve, monkeypatch):
    monkeypatch.setattr(guard, "FIRST_READ_S", 3)
    srv = serve(max_connections=4)
    held = [socket.create_connection(("127.0.0.1", srv.server_port)) for _ in range(4)]
    time.sleep(0.3)
    assert srv.conns.peers == {"127.0.0.1": 3}  # the cap is three quarters: one was shed
    assert srv.conns.take("other")  # room is left for other peers
    srv.conns.release("other")
    for sock in held:
        sock.close()

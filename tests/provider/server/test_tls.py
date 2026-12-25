"""mutual TLS: client identity (URI SAN) check and in-place certificate reload."""

import contextlib
import os
import shutil
import socket
import ssl
import time
from dataclasses import replace

import pytest

from citemind.config import Tls
from citemind.provider.server import auth, guard, http

from .conftest import SYNAPSE, TOKEN, Client
from .pki import Authority

WRITER = "spiffe://synapse.internal/ingest"
WRITE = "w-token"  # noqa: S105
pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl CLI")


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    root = tmp_path_factory.mktemp("pki")
    good, other = Authority(root / "good", "ca"), Authority(root / "other", "other")
    return {
        "good": good,
        "server": good.issue("server", server=True),
        "synapse": good.issue("synapse", server=False, uri=SYNAPSE),
        "writer": good.issue("writer", server=False, uri=WRITER),
        "stranger_san": good.issue("stranger-san", server=False, uri="spiffe://evil/x"),
        "wrong_ca": other.issue("wrong-ca", server=False, uri=SYNAPSE),
    }


@pytest.fixture
def tls(pki, tmp_path):
    """Copies of the server files, so a test may renew them in place."""
    paths = {n: tmp_path / n for n in ("server.crt", "server.key", "ca.crt")}
    shutil.copy(pki["server"].crt, paths["server.crt"])
    shutil.copy(pki["server"].key, paths["server.key"])
    shutil.copy(pki["good"].ca, paths["ca.crt"])
    return Tls(str(paths["server.crt"]), str(paths["server.key"]), str(paths["ca.crt"]))


def client_context(pki, cert=None, ca=None) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=str(ca or pki["good"].ca))
    if cert:
        ctx.load_cert_chain(cert.crt, cert.key)
    return ctx


def tls_server(serve, tls, **kw):
    return serve({"tls": tls}, reloader=auth.TlsReloader(tls, **kw))


def get(srv, ctx, path="/v1/capabilities"):
    return Client(srv.server_port, ctx).request("GET", path)


def test_allowed_identity_is_served(serve, tls, pki):
    srv = tls_server(serve, tls)
    assert get(srv, client_context(pki, pki["synapse"]))[0] == 200


def test_other_identity_from_the_same_ca_is_403(serve, tls, pki):
    srv = tls_server(serve, tls)
    status, _, body = get(srv, client_context(pki, pki["stranger_san"]))
    assert (status, body["error"]) == (403, "forbidden")
    assert get(srv, client_context(pki, pki["stranger_san"]), "/healthz")[0] == 200  # probes ok


def test_right_identity_still_needs_the_bearer_token(serve, tls, pki):
    srv = tls_server(serve, tls)
    ctx = client_context(pki, pki["synapse"])
    assert Client(srv.server_port, ctx).request("GET", "/v1/capabilities", token=None)[0] == 401


@pytest.mark.parametrize("who", [None, "wrong_ca"])
def test_no_cert_or_cert_from_another_ca_fails_the_handshake(serve, tls, pki, who):
    srv = tls_server(serve, tls)
    ctx = client_context(pki, pki[who] if who else None)
    with pytest.raises((ssl.SSLError, OSError)):
        get(srv, ctx)


def test_plain_http_to_a_tls_server_gets_nothing(serve, tls):
    srv = tls_server(serve, tls)
    with pytest.raises(OSError):  # noqa: PT011
        Client(srv.server_port).request("GET", "/healthz")


def peer_der(srv, ctx) -> bytes:
    addr = ("127.0.0.1", srv.server_port)
    with socket.create_connection(addr, timeout=5) as raw:
        return ctx.wrap_socket(raw, server_hostname="localhost").getpeercert(binary_form=True)


def test_cert_is_reloaded_in_place_without_restart(serve, tls, pki):
    srv = tls_server(serve, tls, interval_s=0)
    ctx = client_context(pki, pki["synapse"])
    before = peer_der(srv, ctx)
    assert peer_der(srv, ctx) == before
    renewed = pki["good"].issue("server2", server=True)
    # an operator renews the files in place: same paths, new content
    with open(tls.cert, "wb") as f, open(renewed.crt, "rb") as src:
        f.write(src.read())
    with open(tls.key, "wb") as f, open(renewed.key, "rb") as src:
        f.write(src.read())
    after = peer_der(srv, ctx)
    assert after != before
    assert get(srv, ctx)[0] == 200  # and the server still serves


def test_half_written_renewal_keeps_the_old_cert(serve, tls, pki):
    srv = tls_server(serve, tls, interval_s=0)
    ctx = client_context(pki, pki["synapse"])
    before = peer_der(srv, ctx)
    renewed = pki["good"].issue("server3", server=True)
    with open(tls.cert, "wb") as f, open(renewed.crt, "rb") as src:
        f.write(src.read())  # the new cert lands first: it does not match the old key
    assert peer_der(srv, ctx) == before and get(srv, ctx)[0] == 200
    with open(tls.key, "wb") as f, open(renewed.key, "rb") as src:
        f.write(src.read())  # the key arrives: the next connection gets the new cert
    assert peer_der(srv, ctx) != before
    with open(tls.cert, "wb") as f:
        f.write(b"garbage")  # a corrupt file never takes the server down
    assert get(srv, ctx)[0] == 200


def test_reload_is_rate_limited_and_survives_a_missing_file(serve, tls, pki):
    clock = [0.0]
    reloader = auth.TlsReloader(tls, interval_s=60, clock=lambda: clock[0])
    srv = serve({"tls": tls}, reloader=reloader)
    ctx = client_context(pki, pki["synapse"])
    before = peer_der(srv, ctx)
    renewed = pki["good"].issue("server4", server=True)
    shutil.copy(renewed.crt, tls.cert)
    shutil.copy(renewed.key, tls.key)
    assert peer_der(srv, ctx) == before  # not checked again within the interval
    clock[0] = 61
    assert peer_der(srv, ctx) != before
    clock[0] = 200
    shutil.os.remove(tls.cert)  # renewal in progress
    assert get(srv, ctx)[0] == 200


def test_tls_needs_a_client_identity(cfg, retriever, tls):
    from dataclasses import replace

    from citemind.provider.server import http

    with pytest.raises(ValueError, match="allowed_san"):
        http.make_server(
            replace(cfg, tls=tls, allowed_san=[]), retriever, "t", auth.TlsReloader(tls)
        )


def test_a_failed_reload_is_retried_at_the_next_interval(tls, monkeypatch):
    clock = [0.0]
    reloader = auth.TlsReloader(tls, interval_s=1, clock=lambda: clock[0])
    first, real, tries = reloader.context, auth.tls_context, []

    def flaky(config):
        tries.append(1)
        if len(tries) == 1:
            raise OSError("transient")
        return real(config)

    monkeypatch.setattr(auth, "tls_context", flaky)
    stat = os.stat(tls.cert)
    os.utime(
        tls.cert, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9)
    )  # one change, never repeated
    clock[0] = 2
    assert reloader.context is first  # the transient failure keeps the old certificate
    clock[0] = 4
    assert reloader.context is not first and len(tries) == 2


def ingest_server(serve, tls, make_store, **over):
    srv = serve(
        {"tls": tls, "write_allowed_san": [WRITER], **over},
        reloader=auth.TlsReloader(tls),
        store=make_store(),
        write_token=WRITE,
    )
    return srv


def test_i1_a_read_identity_cannot_write_and_a_write_identity_cannot_read(
    serve, tls, pki, make_store, put_body
):
    srv = ingest_server(serve, tls, make_store)
    reader, writer = client_context(pki, pki["synapse"]), client_context(pki, pki["writer"])
    read_route = get(srv, writer)  # the write identity with the read token
    assert (read_route[0], read_route[2]["error"]) == (403, "forbidden")
    ground = {"query": "fee", "labels": ["public"], "deadline_ms": 900}
    assert Client(srv.server_port, writer).request("POST", "/v1/ground", ground)[0] == 403
    for method, path in [("GET", "/v1/documents"), ("PUT", "/v1/documents/fees")]:
        body = put_body() if method == "PUT" else None
        status, _, out = Client(srv.server_port, reader).request(method, path, body, token=WRITE)
        assert (status, out["error"]) == (403, "forbidden")
    ok = Client(srv.server_port, writer).request(
        "PUT", "/v1/documents/fees", put_body(), token=WRITE
    )
    assert ok[0] == 200
    wrong_token = Client(srv.server_port, writer).request("GET", "/v1/documents", token=TOKEN)
    assert wrong_token[0] == 401  # the right identity still needs the write token


def test_i1_mutual_tls_ingest_needs_a_separate_write_identity(
    serve, tls, make_store, cfg, retriever
):
    reloader, store = auth.TlsReloader(tls), make_store()
    for san in ([], [SYNAPSE], [WRITER, SYNAPSE]):
        c = replace(cfg, tls=tls, write_allowed_san=san)
        with pytest.raises(ValueError, match="write_allowed_san"):
            http.make_server(c, retriever, TOKEN, reloader, store, WRITE)


def test_m4_silent_tls_sockets_are_cut_and_do_not_starve_a_caller(serve, tls, pki, monkeypatch):
    monkeypatch.setattr(guard, "FIRST_READ_S", 0.4)
    srv = serve({"tls": tls}, reloader=auth.TlsReloader(tls), max_connections=4)
    stalled = [socket.create_connection(("127.0.0.1", srv.server_port)) for _ in range(4)]
    time.sleep(0.2)
    assert srv.conns.peers == {"127.0.0.1": 3}  # no ClientHello: three held, one shed at accept
    time.sleep(0.8)  # the held ones are cut by the first-read timer
    assert get(srv, client_context(pki, pki["synapse"]))[0] == 200
    for sock in stalled:
        sock.settimeout(2)
        with contextlib.suppress(ConnectionResetError):
            assert sock.recv(1) == b""
        sock.close()
    assert srv.conns.take("other")  # room is left for other peers
    srv.conns.release("other")

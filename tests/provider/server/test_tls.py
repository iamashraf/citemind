"""mutual TLS: client identity (URI SAN) check and in-place certificate reload."""

import os
import shutil
import socket
import ssl

import pytest

from citemind.config import Tls
from citemind.provider.server import auth

from .conftest import SYNAPSE, Client
from .pki import Authority

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl CLI")


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    root = tmp_path_factory.mktemp("pki")
    good, other = Authority(root / "good", "ca"), Authority(root / "other", "other")
    return {
        "good": good,
        "server": good.issue("server", server=True),
        "synapse": good.issue("synapse", server=False, uri=SYNAPSE),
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

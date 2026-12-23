"""Provider-side rows S1, S10, plus auth, body cap, concurrency cap, logs and startup refusals."""

import json
import socket
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from citemind.cli import app
from citemind.config import Limits
from citemind.provider.server import auth, http
from citemind.provider.snapshot import Snapshot
from citemind.provider.subspans import SCHEME

from .conftest import TOKEN, FakeRetriever, hit

CANARY = "CANARY-9f3a71-do-not-log"


def test_s1_error_bodies_and_statuses(serve):
    c = serve().client
    cases = {
        401: c.request("POST", "/v1/ground", {}, token=None),
        404: c.request("GET", "/nope"),
        405: c.request("GET", "/v1/ground"),
        415: c.request("POST", "/v1/ground", {}, headers={"Content-Type": "text/plain"}),
        400: c.request("POST", "/v1/ground", raw="{not json"),
        422: c.ground(query=None),
    }
    for status, (got, _, body) in cases.items():
        assert got == status and isinstance(body["error"], str)
    assert cases[401][1]["WWW-Authenticate"] == "Bearer"


def test_s1_500_has_an_error_body(serve):
    class Broken(FakeRetriever):
        @property
        def labels(self):
            raise RuntimeError(CANARY)

        @labels.setter
        def labels(self, _):  # FakeRetriever.__init__ assigns it
            pass

    status, _, body = serve(ret=Broken()).client.request("GET", "/v1/capabilities")
    assert (status, body["error"]) == (500, "internal") and CANARY not in str(body)


def test_s1_503_has_retry_after_and_hides_the_cause(serve, log_lines):
    ret = FakeRetriever([hit()])
    ret.error = RuntimeError(CANARY)
    status, headers, body = serve(ret=ret).client.ground()
    assert (status, body["error"], headers["Retry-After"]) == (503, "unavailable", "1")
    assert body["retry_after_ms"] == 1000
    assert CANARY not in str(body) + "".join(log_lines())


def test_body_cap_is_refused_before_reading(serve):
    srv = serve(max_body_bytes=200)
    status, _, body = srv.client.ground(query="x" * 300)
    assert (status, body["error"]) == (413, "too_large")
    assert srv.retriever.calls == []
    assert srv.client.ground()[0] == 200  # the server is still fine


def test_query_over_limit_is_422_not_413(serve):
    assert serve().client.ground(query="x" * 301)[0] == 422


def test_s2_concurrency_cap_returns_503_overloaded_with_retry_after(serve):
    ret = FakeRetriever([hit(1, 0.9)])
    ret.gate = threading.Event()
    srv = serve(ret=ret, max_concurrency=2)
    results = []
    workers = [
        threading.Thread(target=lambda: results.append(srv.client.ground()[0])) for _ in range(2)
    ]
    for w in workers:
        w.start()
    for _ in range(2):
        assert ret.entered.acquire(timeout=5)  # both slots are held inside search
    status, headers, body = srv.client.ground()
    assert (status, body["error"], headers["Retry-After"]) == (503, "overloaded", "1")
    assert body["retry_after_ms"] == 1000
    assert srv.client.request("GET", "/v1/capabilities")[0] == 200  # reads are not capped
    ret.gate.set()
    for w in workers:
        w.join(5)
    assert results == [200, 200]
    assert srv.client.ground()[0] == 200  # slots are released


def test_auth_deny_by_default(serve):
    c = serve().client
    assert c.ground()[0] == 200
    assert c.request("GET", "/v1/capabilities", token=None)[0] == 401
    assert c.request("GET", "/v1/capabilities", token="wrong")[0] == 401  # noqa: S106
    basic = {"Authorization": "Basic " + TOKEN}
    assert c.request("GET", "/v1/capabilities", headers=basic, token=None)[0] == 401
    assert c.request("GET", "/healthz", token=None)[0] == 200  # probes need no token
    assert c.request("GET", "/readyz", token=None)[0] == 200


def test_bearer_compare_is_constant_time(monkeypatch):
    calls = []
    real = auth.hmac.compare_digest
    monkeypatch.setattr(auth.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    assert auth.bearer_ok(f"Bearer {TOKEN}", TOKEN) and not auth.bearer_ok("Bearer x", TOKEN)
    assert len(calls) == 2


def logged(log_lines, needle: str) -> str:
    for _ in range(100):
        if line := next((x for x in log_lines() if needle in x), None):
            return line
        time.sleep(0.01)
    raise AssertionError(f"no log line with {needle}")


def test_s10_trace_id_and_request_id_are_logged(serve, log_lines):
    trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    tp = f"00-{trace}-00f067aa0ba902b7-01"
    srv = serve()
    _, _, body = srv.client.request(
        "POST", "/v1/ground", {"query": "late fee", "labels": ["public"], "deadline_ms": 900},
        headers={"traceparent": tp},
    )  # fmt: skip
    line = logged(log_lines, "/v1/ground")  # the server logs just after it replies
    assert f"trace={trace}" in line and f"req={body['request_id']}" in line
    srv.client.request("GET", "/healthz", headers={"traceparent": "garbage"})
    assert "trace=-" in logged(log_lines, "/healthz")


def test_no_query_or_evidence_text_in_logs(serve, log_lines):
    ret = FakeRetriever([hit(1, 0.9, text=f"{CANARY} document body")])
    c = serve(ret=ret).client
    c.ground(query=f"what is {CANARY}")  # found
    c.ground(query=CANARY * 40)  # too long: 422
    c.request("POST", "/v1/ground", raw=f'{{"query": "{CANARY}"')  # malformed JSON: 400
    c.ground(query=CANARY, as_of="not-a-date")  # 422
    ret.error = ValueError(CANARY)
    c.ground(query=f"{CANARY} again")  # retriever fails: 503
    logged(log_lines, "503")
    logs = "\n".join(log_lines())
    assert "/v1/ground" in logs and CANARY not in logs


def test_refuses_to_start_without_min_score(cfg, retriever):
    with pytest.raises(ValueError, match="min_score"):
        http.make_server(replace(cfg, min_score=None), retriever, TOKEN)


def test_refuses_to_start_when_calibrated_for_another_model(cfg, retriever):
    ok = replace(cfg, calibrated_model="nomic-embed-text", calibrated_scheme=SCHEME)
    http.make_server(ok, retriever, TOKEN, embedding_model="nomic-embed-text").server_close()
    for calibrated in (None, "mxbai-embed-large"):
        with pytest.raises(ValueError, match="calibrated_model"):
            http.make_server(
                replace(ok, calibrated_model=calibrated), retriever, TOKEN,
                embedding_model="nomic-embed-text",
            )  # fmt: skip


def test_refuses_to_start_when_calibrated_for_another_scheme(cfg, retriever):
    ok = replace(cfg, calibrated_model="nomic-embed-text")
    for scheme in (None, "sections-only"):
        with pytest.raises(ValueError, match="calibrated_scheme"):
            http.make_server(
                replace(ok, calibrated_scheme=scheme), retriever, TOKEN,
                embedding_model="nomic-embed-text",
            )  # fmt: skip


STUB = SimpleNamespace(model="nomic-embed-text", embed=lambda *a, **k: [[1.0]])


def test_cli_refuses_a_model_the_gate_was_not_measured_with(tmp_path, monkeypatch):
    with open("config.yaml") as f:
        raw = yaml.safe_load(f)
    raw["provider"]["calibrated_model"] = "mxbai-embed-large"
    (tmp_path / "token").write_text(TOKEN)
    raw["provider"]["token_file"] = str(tmp_path / "token")
    raw["provider"]["vector_cache_dir"] = str(tmp_path / "vec")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(raw))
    empty = Snapshot((), np.zeros((0, 2), dtype=np.float32), "v0")
    monkeypatch.setattr("citemind.cli_provider.build_snapshot", lambda *a, **k: empty)
    monkeypatch.setattr("citemind.cli_provider.OllamaClient", lambda *a, **k: STUB)
    result = CliRunner().invoke(app, ["provider", "--config", str(cfg_file)])
    assert result.exit_code == 1 and "calibrated_model" in result.output


@pytest.mark.parametrize(
    "over",
    [{"low_confidence_score": 0.1}, {"host": "0.0.0.0"}],  # noqa: S104
)
def test_refuses_unsafe_config(cfg, retriever, over):
    with pytest.raises(ValueError, match="provider|loopback"):
        http.make_server(replace(cfg, **over), retriever, TOKEN)


def raw_exchange(port: int, data: bytes) -> tuple[int, dict]:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(data)
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while chunk := sock.recv(65536):
            chunks.append(chunk)
    head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    assert b"application/json" in head and b"BaseHTTP" not in head and b"Python" not in head
    return int(head.split()[1]), json.loads(body)


@pytest.mark.parametrize(
    ("data", "status", "code"),
    [
        (b"TRACE / HTTP/1.1\r\n\r\n", 501, "not_implemented"),
        (b"GET / HTTP/9.9\r\n\r\n", 505, "http_version"),
        (b"GET / HTTP/1.1\r\nX: " + b"a" * 70_000 + b"\r\n\r\n", 431, "headers_too_large"),
        (b"GET /" + b"a" * 70_000 + b" HTTP/1.1\r\n\r\n", 414, "uri_too_long"),
        (b"garbage\r\n\r\n", 400, "invalid"),
    ],
)
def test_errors_before_routing_use_the_json_schema(serve, data, status, code):
    got, body = raw_exchange(serve().server_port, data)
    assert (got, body["error"]) == (status, code) and body["request_id"]


def test_non_ascii_content_length_is_400_not_500(serve):
    req = b"POST /v1/ground HTTP/1.1\r\nContent-Type: application/json\r\n"
    req += f"Authorization: Bearer {TOKEN}\r\n".encode() + b"Content-Length: \xb2\r\n\r\n"
    status, body = raw_exchange(serve().server_port, req)
    assert (status, body["error"]) == (400, "invalid")


def test_utf16_body_is_refused(serve):
    body = json.dumps({"query": "q", "labels": ["public"], "deadline_ms": 900}).encode("utf-16")
    assert serve().client.request("POST", "/v1/ground", raw=body)[0] == 400


@pytest.mark.parametrize(
    "over",
    [
        {"name": "CiteMind"}, {"name": "a" * 21}, {"name": "1x"},
        {"limits": Limits(max_concurrency=0)}, {"limits": Limits(max_item_chars=50_001)},
        {"limits": Limits(max_query_chars=301)}, {"limits": Limits(max_body_bytes=0)},
        {"limits": Limits(max_total_spans=0)},
    ],
)  # fmt: skip
def test_refuses_bad_name_and_limits(cfg, retriever, over):
    with pytest.raises(ValueError, match="provider"):
        http.make_server(replace(cfg, **over), retriever, TOKEN)


def test_refuses_empty_token(cfg, retriever, tmp_path):
    with pytest.raises(ValueError, match="token"):
        http.make_server(cfg, retriever, "")
    empty = tmp_path / "t"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        auth.load_token(empty)


def test_cli_refuses_without_min_score(tmp_path, monkeypatch):
    with open("config.yaml") as f:
        raw = yaml.safe_load(f)
    raw["provider"]["min_score"] = None
    (tmp_path / "token").write_text(TOKEN)
    raw["provider"]["token_file"] = str(tmp_path / "token")
    raw["provider"]["vector_cache_dir"] = str(tmp_path / "vec")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(raw))
    empty = Snapshot((), np.zeros((0, 2), dtype=np.float32), "v0")
    monkeypatch.setattr("citemind.cli_provider.build_snapshot", lambda *a, **k: empty)
    monkeypatch.setattr("citemind.cli_provider.OllamaClient", lambda *a, **k: STUB)
    result = CliRunner().invoke(app, ["provider", "--config", str(cfg_file)])
    assert result.exit_code == 1 and "min_score" in result.output

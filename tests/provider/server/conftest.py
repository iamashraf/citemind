import json
import logging
import ssl
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.client import HTTPConnection, HTTPSConnection

import pytest

from citemind.config import Limits, Provider
from citemind.provider.server import http as provider_http
from citemind.provider.server.ground import Hit

TOKEN = "s3cret-token"  # noqa: S105
SYNAPSE = "spiffe://synapse.internal/knowledge"
BASE = {"query": "late fee", "labels": ["public", "verified"], "deadline_ms": 2000}


def hit(n: int = 1, score: float = 0.8, labels=("public", "verified"), **kw) -> Hit:
    fields = {
        "id": f"citemind:cards/fees@2026-01-01#s{n}",
        "text": f"The  late fee\n is £12 ({n}).",
        "document_id": "cards/fees",
        "title": "Card fees",
        "heading_path": "Card fees > Late",
        "labels": labels,
        "effective_date": "2026-01-01",
        "superseded_by": None,
        "score": score,
    }
    return Hit(**{**fields, **kw})


class FakeRetriever:
    def __init__(self, hits=(), index_version="v1", labels=("public", "verified")):
        self.hits, self.index_version, self.labels = list(hits), index_version, frozenset(labels)
        self.calls: list[tuple[str, frozenset[str], int]] = []
        self.views: list[tuple[bool, str | None]] = []  # (include_superseded, as_of) per call
        self.delay = 0.0
        self.gate: threading.Event | None = None  # search waits on it
        self.entered = threading.Semaphore(0)
        self.error: Exception | None = None
        self.leaky = False  # ignore labels, as a buggy retriever would
        self.scope = None  # a ScopeIndex, when a test wants the typed guard
        self.past_scope = None

    def search(self, query, labels, k, timeout=None, include_superseded=False, as_of=None):
        self.calls.append((query, labels, k))
        self.views.append((include_superseded, as_of))
        self.entered.release()
        if self.gate:
            self.gate.wait(5)
        if self.delay:
            threading.Event().wait(self.delay)
        if self.error:
            raise self.error
        return [h for h in self.hits if self.leaky or set(h.labels) <= labels][:k]


@pytest.fixture
def cfg(tmp_path):
    return Provider(
        name="citemind", host="127.0.0.1", port=0, token_file=str(tmp_path / "token"),
        allowed_san=[SYNAPSE], min_score=0.6, low_confidence_score=0.7, limits=Limits(),
    )  # fmt: skip


@pytest.fixture
def retriever():
    return FakeRetriever([hit(1, 0.9), hit(2, 0.65)])


@contextmanager
def running(server):
    thread = threading.Thread(target=lambda: server.serve_forever(0.01), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


class Client:
    """A tiny HTTP client: returns (status, headers, json body)."""

    def __init__(self, port: int, context: ssl.SSLContext | None = None):
        self.port, self.context = port, context

    def request(self, method, path, body=None, headers=None, token=TOKEN, raw=None):
        if self.context:
            conn = HTTPSConnection("127.0.0.1", self.port, context=self.context)
        else:
            conn = HTTPConnection("127.0.0.1", self.port)
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        data = raw if raw is not None else (json.dumps(body) if body is not None else None)
        try:
            conn.request(method, path, data, hdrs)
            resp = conn.getresponse()
            text = resp.read()
            return resp.status, resp.headers, json.loads(text) if text else None
        finally:
            conn.close()

    def ground(self, **over):
        body = {**BASE, **over}
        return self.request("POST", "/v1/ground", {k: v for k, v in body.items() if v is not None})


@pytest.fixture
def serve(cfg, retriever):
    """serve(cfg=..., retriever=...) -> Client; stopped at teardown."""
    stack = []

    def start(
        cfg_over=None,
        ret=None,
        reloader=None,
        store=None,
        write_token=None,
        gate=None,
        purge_token=None,
        **limits,
    ):
        c = replace(cfg, **(cfg_over or {}))
        if limits:
            c = replace(c, limits=replace(c.limits, **limits))
        server = provider_http.make_server(
            c,
            ret or retriever,
            TOKEN,
            reloader,
            store,
            write_token,
            gate=gate,
            purge_token=purge_token,
        )
        ctx = running(server)
        ctx.__enter__()
        stack.append(ctx)
        server.client = Client(server.server_port)
        return server

    yield start
    for ctx in stack:
        ctx.__exit__(None, None, None)


@pytest.fixture
def log_lines(caplog):
    caplog.set_level(logging.INFO, logger="citemind.provider")
    return lambda: [r.getMessage() for r in caplog.records]

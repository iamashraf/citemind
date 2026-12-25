"""The provider API over HTTP: POST /v1/ground, GET /v1/capabilities, /healthz, /readyz.

Standard library only. No response or log line holds a question, a document or exception text.
"""

import json
import logging
import math
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

from citemind.config import Provider
from citemind.provider.server import auth, documents, startup
from citemind.provider.server.contract import (
    PRE_ROUTE_ERRORS,
    RETRY_AFTER,
    Invalid,
    Unsupported,
    capabilities,
    error_body,
    validate,
)
from citemind.provider.server.ground import Gate, Retriever, ground
from citemind.provider.server.guard import Connections, FirstReadGuard
from citemind.provider.server.latency import Latency
from citemind.provider.store import DocumentStore

log = logging.getLogger("citemind.provider")
_TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}")
ROUTES = {
    ("POST", "/v1/ground"): "ground",
    ("GET", "/v1/capabilities"): "capabilities",
    ("GET", "/healthz"): "healthz",
    ("GET", "/readyz"): "readyz",
}


def _timings(received: float, admitted: float, done: float, parts: dict) -> dict:
    """v0.6 timings_ms: whole milliseconds, floored, with total rounded up so the sum fits it.

    verify is the rest of the work after retrieval and the model. There is no answer cache."""
    retrieve, model = parts.get("retrieve", 0.0), parts.get("model", 0.0)
    queue = admitted - received
    verify = max(0.0, done - admitted - retrieve - model)
    ms = {
        "retrieve": int(retrieve * 1000),
        "queue": int(queue * 1000),
        "model": int(model * 1000),
        "verify": int(verify * 1000),
        "total": math.ceil((done - received) * 1000),
    }
    return {"cache": "miss", "timings_ms": ms}


class Handler(FirstReadGuard, BaseHTTPRequestHandler):
    timeout = 10  # a stalled client frees its thread
    server_version = "citemind"
    sys_version = ""
    peer_cert: dict
    received: float
    began: float  # when the request line and headers were parsed: the clock of timings_ms
    request_id: str
    trace: str = "-"
    body_read = False

    @property
    def srv(self) -> _Server:
        return cast("_Server", self.server)

    def setup(self) -> None:
        self.received = time.monotonic()  # the host's clock includes the TLS handshake
        self._arm()
        try:
            if self.srv.reloader:  # the handshake runs in the request thread: a stalled peer
                self.request.settimeout(self.timeout)  # cannot block accept, and a failure
                self.request.do_handshake()  # reaches no route
                self.peer_cert = self.request.getpeercert() or {}
            super().setup()
        except BaseException:
            self._disarm()
            raise

    def log_message(self, format, *args) -> None:
        """Silent: the default writes the request line, and error lines can echo input."""

    def send_error(self, code, message=None, explain=None) -> None:
        """Replaces the HTML page the base class writes, which echoes request input."""
        self.close_connection = True
        self.request_id = getattr(self, "request_id", None) or uuid.uuid4().hex
        self._fail(code, PRE_ROUTE_ERRORS.get(code, "invalid"))

    def _unread(self) -> bool:
        head = getattr(self, "headers", None)  # absent when the request line was refused
        return bool(head) and not self.body_read and head.get("Content-Length", "0") != "0"

    def _send(self, status: int, payload: dict, headers: dict | None = None) -> int:
        body = json.dumps(payload).encode()
        self.send_response(status)
        for key, value in {"Content-Type": "application/json", **(headers or {})}.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        if status >= 400 and self._unread():
            self.send_header("Connection", "close")  # the unread body is not the next request
        self.end_headers()
        self.wfile.write(body)
        return status

    def _fail(self, status: int, code: str, field: str | None = None, close: bool = False) -> int:
        self.close_connection = self.close_connection or close
        retry = RETRY_AFTER if status in (429, 503) else None
        return self._send(status, error_body(code, field, self.request_id), retry)

    def _read_json(self, limit: int) -> object:
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            raise Invalid("content_type")
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            raise Invalid("body")
        if int(length) > limit:  # refused before the body is read
            raise Invalid("too_large")
        raw = self.rfile.read(int(length))
        self.body_read = True
        try:
            return json.loads(raw.decode("utf-8"))  # not UTF-16/32
        except ValueError, RecursionError:  # includes bad UTF-8 and a body nested too deep
            raise Invalid("body") from None

    def _ground(self) -> int:
        try:
            request = validate(
                self._read_json(self.srv.cfg.limits.max_body_bytes), self.srv.cfg.limits
            )
        except Unsupported as err:
            return self._fail(422, "unsupported_field", str(err))
        except Invalid as err:
            field = str(err)
            if field == "content_type":
                return self._fail(415, "invalid", field)
            if field == "too_large":
                self.close_connection = True  # the unread body must not be parsed as a request
                return self._fail(413, "too_large", "body")
            return self._fail(400 if field == "body" else 422, "invalid", field)
        srv = self.srv
        if not srv.slots.acquire(blocking=False):  # no queue: a full provider says busy at once
            srv.latency.shed()
            return self._fail(429, "busy")
        try:
            admitted = time.monotonic()
            # deadline_ms is the time left when the host sent it: queue and body read count
            deadline_at = self.received + request.deadline_ms / 1000
            parts: dict = {}
            reply = ground(srv.retriever, request, srv.cfg, deadline_at, gate=srv.gate, by=parts)
            done = time.monotonic()
            srv.latency.record(reply["status"], round((done - self.began) * 1000))
            if reply.get("reason") == "deadline":
                srv.latency.deadline_decline()
            if request.timings:
                reply = {**reply, **_timings(self.began, admitted, done, parts)}
            return self._send(200, {**reply, "request_id": self.request_id})
        except Exception as err:  # embedder down, bad retriever, any bug: one fixed body
            log.error("ground failed: %s", type(err).__name__)
            return self._fail(503, "unavailable")
        finally:
            self.srv.slots.release()

    def _denied(self, token: str, identities: list[str]) -> int | None:
        """Sends 403 or 401 and returns the status, or None when the caller may pass."""
        if self.srv.reloader and not auth.san_allowed(self.peer_cert, identities):
            return self._fail(403, "forbidden")
        given, purge = self.headers.get("Authorization", ""), self.srv.purge_token
        if not auth.bearer_ok(given, token):
            # a known token outside its scope: the purge token only purges and verifies, and a
            # leaked write token can withdraw, never purge
            other = self.srv.write_token if token == purge else purge
            if other and auth.bearer_ok(given, other):
                return self._fail(403, "forbidden")
            return self._send(
                401, error_body("unauthorized", request_id=self.request_id),
                {"WWW-Authenticate": "Bearer"},
            )  # fmt: skip
        return None

    def _write_denied(self, scope: str = "write") -> int | None:
        """scope write: the write token. purge: the purge token. verify (GET one id): either."""
        purge, header = self.srv.purge_token, self.headers.get("Authorization", "")
        if purge and (scope == "purge" or scope == "verify" and auth.bearer_ok(header, purge)):
            return self._denied(purge, self.srv.cfg.write_allowed_san)  # the ingest identity
        return self._denied(self.srv.write_token or "", self.srv.cfg.write_allowed_san)

    def _route(self) -> int:
        path, _, query = self.path.partition("?")
        if path == documents.PREFIX or path.startswith(documents.PREFIX + "/"):
            if self.srv.store is None:  # ingest is off: the routes do not exist
                return self._fail(404, "not_found")
            purging = self.srv.purge_token is not None
            return documents.serve(self, self.srv.store, path, query, purging)
        allowed = [m for m, p in ROUTES if p == path]
        if not allowed:
            return self._fail(404, "not_found")
        if path.startswith("/v1/") and (
            denied := self._denied(self.srv.token, self.srv.cfg.allowed_san)
        ):
            return denied  # credentials first, so a stranger learns no more than a 401
        if self.command not in allowed:
            return self._send(
                405, error_body("method_not_allowed", request_id=self.request_id),
                {"Allow": ", ".join(allowed)},
            )  # fmt: skip
        match ROUTES[self.command, path]:
            case "ground":
                return self._ground()
            case "capabilities":
                r = self.srv.retriever
                ingest = self.srv.store is not None
                caps = capabilities(
                    self.srv.cfg, r.index_version, r.labels, self.srv.latency, ingest
                )
                if self.srv.purge_token:  # rev 8: no backups are made, nothing is left to expire
                    caps["supports"]["purge"] = True
                    caps["limits"] |= {"purge_complete_days": 0, "backup_retention_days": 0}
                return self._send(200, caps)
            case _:
                return self._send(200, {"status": "ok"})

    def _handle(self) -> None:
        start = self.received
        self.began = time.monotonic()
        self.request_id = uuid.uuid4().hex
        self.body_read = False
        match = _TRACEPARENT.fullmatch(self.headers.get("traceparent", ""))
        self.trace = match[1] if match else "-"
        try:
            status = self._route()
        except TimeoutError:  # the body did not arrive in time
            status = self._fail(408, "timeout", close=True)
        except Exception as err:  # a bug must not drop the connection without a body
            log.error("request failed: %s", type(err).__name__)
            status = self._fail(500, "internal")
        # never the query, headers or body: only fixed fields and ids
        log.info(
            "%s %s %d %dms req=%s trace=%s",
            self.command,
            self.path.partition("?")[0][:200],
            status,
            round((time.monotonic() - start) * 1000),
            self.request_id,
            self.trace,
        )

    do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _handle


class _Server(ThreadingHTTPServer):
    request_queue_size = 128  # the default 5 resets a burst of connections
    daemon_threads = True
    cfg: Provider
    token: str
    retriever: Retriever  # replaced by one assignment, so a request reads one corpus
    reloader: auth.TlsReloader | None
    slots: threading.BoundedSemaphore  # ground requests in flight
    conns: Connections  # open connections: a stalled peer holds one, not a thread pool
    store: DocumentStore | None  # None: ingest is off
    write_token: str | None
    purge_token: str | None  # None: purge is not declared
    gate: Gate | None  # None: the answerability gate is off
    latency: Latency  # rolling latency and shed counts, published in capabilities

    def process_request(self, request, client_address) -> None:
        peer = client_address[0]
        if not self.conns.take(peer):  # shed at accept time, never block the loop
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:  # the thread did not start: the slot would leak
            self.conns.release(peer)
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.conns.release(client_address[0])

    def get_request(self):
        conn, addr = self.socket.accept()
        if self.reloader:
            ctx = self.reloader.context
            conn = ctx.wrap_socket(conn, server_side=True, do_handshake_on_connect=False)
        return conn, addr

    def handle_error(self, request, client_address) -> None:
        # the default prints a traceback and the peer address; a failed handshake is routine
        log.warning("connection failed: %s", type(sys.exception()).__name__)


def make_server(
    cfg: Provider,
    retriever: Retriever,
    token: str,
    reloader: auth.TlsReloader | None = None,
    store: DocumentStore | None = None,
    write_token: str | None = None,
    embedding_model: str | None = None,
    gate: Gate | None = None,
    purge_token: str | None = None,
) -> ThreadingHTTPServer:
    """Refuses to start without a gate for this model, a token, a TLS identity or a write token."""
    startup.check(cfg, token, reloader, store, write_token, embedding_model, gate, purge_token)
    server = _Server((cfg.host, cfg.port), Handler)
    server.cfg, server.token, server.retriever, server.reloader = cfg, token, retriever, reloader
    server.store, server.write_token, server.gate = store, write_token or None, gate
    server.purge_token = purge_token or None
    server.conns = Connections(cfg.limits.max_connections)
    server.slots = threading.BoundedSemaphore(cfg.limits.max_concurrency)
    server.latency = Latency()
    return server

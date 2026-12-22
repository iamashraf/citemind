"""The provider API over HTTP: POST /v1/ground, GET /v1/capabilities, /healthz, /readyz.

Standard library only. No response or log line holds a question, a document or exception text.
"""

import hmac
import json
import logging
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

from citemind.config import Provider
from citemind.provider.server import auth, documents
from citemind.provider.server.contract import (
    PRE_ROUTE_ERRORS,
    RETRY_AFTER,
    Invalid,
    Unsupported,
    capabilities,
    error_body,
    validate,
)
from citemind.provider.server.ground import Retriever, ground
from citemind.provider.server.guard import Connections, FirstReadGuard
from citemind.provider.store import DocumentStore

log = logging.getLogger("citemind.provider")
LOOPBACK = ("127.0.0.1", "::1", "localhost")
_TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}")
NAME = re.compile(r"[a-z][a-z0-9_-]{0,19}")  # keeps "name:id@date#sN" under Synapse's 200 chars
ROUTES = {
    ("POST", "/v1/ground"): "ground",
    ("GET", "/v1/capabilities"): "capabilities",
    ("GET", "/healthz"): "healthz",
    ("GET", "/readyz"): "readyz",
}


class Handler(FirstReadGuard, BaseHTTPRequestHandler):
    timeout = 10  # a stalled client frees its thread
    server_version = "citemind"
    sys_version = ""
    peer_cert: dict
    received: float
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
        if not self.srv.slots.acquire(blocking=False):
            return self._fail(429, "busy")
        try:
            # deadline_ms is the time left when the host sent it: queue and body read count
            deadline_at = self.received + request.deadline_ms / 1000
            reply = ground(self.srv.retriever, request, self.srv.cfg, deadline_at)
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
        if not auth.bearer_ok(self.headers.get("Authorization", ""), token):
            return self._send(
                401, error_body("unauthorized", request_id=self.request_id),
                {"WWW-Authenticate": "Bearer"},
            )  # fmt: skip
        return None

    def _write_denied(self) -> int | None:
        return self._denied(self.srv.write_token or "", self.srv.cfg.write_allowed_san)

    def _route(self) -> int:
        path, _, query = self.path.partition("?")
        if path == documents.PREFIX or path.startswith(documents.PREFIX + "/"):
            if self.srv.store is None:  # ingest is off: the routes do not exist
                return self._fail(404, "not_found")
            return documents.serve(self, self.srv.store, path, query)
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
                return self._send(
                    200, capabilities(self.srv.cfg, r.index_version, r.labels, ingest)
                )
            case _:
                return self._send(200, {"status": "ok"})

    def _handle(self) -> None:
        start = self.received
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
) -> ThreadingHTTPServer:
    """Refuses to start without a gate for this model, a token, a TLS identity or a write token."""
    if cfg.min_score is None:
        raise ValueError("provider.min_score is unset: measure it on the tune set")
    cfg.check_model(embedding_model)
    if not NAME.fullmatch(cfg.name):
        raise ValueError("provider.name must match [a-z][a-z0-9_-]{0,19}")
    lim = cfg.limits
    if min(vars(lim).values()) < 1 or lim.max_item_chars > 50_000 or lim.max_query_chars > 300:
        raise ValueError("provider.limits is out of range")  # Synapse refuses what exceeds these
    if cfg.low_confidence_score is not None and cfg.low_confidence_score < cfg.min_score:
        raise ValueError("provider.low_confidence_score is below min_score")
    if not token:
        raise ValueError("a bearer token is required")
    if (cfg.tls is None) != (reloader is None):
        raise ValueError("provider.tls and the reloader go together")
    if reloader is None and cfg.host not in LOOPBACK:
        raise ValueError("without TLS the server may only listen on a loopback address")
    if reloader is not None and not cfg.allowed_san:
        raise ValueError("mutual TLS needs provider.allowed_san")
    if (store is None) != (not write_token):
        raise ValueError("provider ingest needs both a store and a write token")
    if write_token and hmac.compare_digest(write_token.encode(), token.encode()):
        raise ValueError("provider write token must differ from the read token")
    if (
        write_token
        and reloader is not None
        and (not cfg.write_allowed_san or set(cfg.write_allowed_san) & set(cfg.allowed_san))
    ):
        raise ValueError("provider.write_allowed_san is needed and must not overlap allowed_san")
    server = _Server((cfg.host, cfg.port), Handler)
    server.cfg, server.token, server.retriever, server.reloader = cfg, token, retriever, reloader
    server.store, server.write_token = store, write_token or None
    server.conns = Connections(cfg.limits.max_connections)
    server.slots = threading.BoundedSemaphore(cfg.limits.max_concurrency)
    return server

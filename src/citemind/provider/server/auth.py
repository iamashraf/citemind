"""Who may call: bearer token, client certificate identity, and in-place certificate reload."""

import hashlib
import hmac
import logging
import ssl
import threading
import time
from collections.abc import Callable
from pathlib import Path

from citemind.config import Tls

log = logging.getLogger("citemind.provider")


def load_token(path: str | Path) -> str:
    token = Path(path).read_text().strip()
    if not token:
        raise ValueError("token file is empty")
    return token


def bearer_ok(header: str, token: str) -> bool:
    scheme, _, given = header.partition(" ")
    # digests have equal lengths, so the compare does not leak the token length
    digest = lambda s: hashlib.sha256(s.encode()).digest()  # noqa: E731
    return scheme.lower() == "bearer" and hmac.compare_digest(digest(given), digest(token))


def san_allowed(cert: dict, allowed: list[str] | tuple[str, ...]) -> bool:
    """True if the client cert holds a URI SAN equal to an allowed value. Exact match only."""
    return any(kind == "URI" and value in allowed for kind, value in cert.get("subjectAltName", ()))


def tls_context(tls: Tls) -> ssl.SSLContext:
    """Mutual TLS: a client without a certificate from client_ca fails the handshake."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(tls.cert, tls.key)
    ctx.load_verify_locations(cafile=tls.client_ca)
    return ctx


class TlsReloader:
    """Hands out the current TLS context. Cert files are renewed in place, so a changed file
    (mtime, size, inode) is reloaded without a restart. A bad or half-written file keeps the old
    context, and the next interval retries."""

    def __init__(
        self,
        tls: Tls,
        interval_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.tls, self.interval_s, self.clock = tls, interval_s, clock
        self._lock = threading.Lock()
        self._ctx = tls_context(tls)  # a bad file at start is fatal
        self._stamp = self._stat()
        self._checked = clock()

    def _stat(self) -> tuple:
        paths = (self.tls.cert, self.tls.key, self.tls.client_ca)
        return tuple((s.st_mtime_ns, s.st_size, s.st_ino) for s in map(Path.stat, map(Path, paths)))

    @property
    def context(self) -> ssl.SSLContext:
        with self._lock:
            if self.clock() - self._checked >= self.interval_s:
                self._checked = self.clock()
                try:
                    stamp = self._stat()
                    if stamp != self._stamp:
                        self._ctx = tls_context(self.tls)
                        self._stamp = stamp  # only after a good load: a failure retries
                        log.info("tls reloaded")
                except OSError, ssl.SSLError:
                    log.warning("tls reload failed, keeping the old certificate")
            return self._ctx

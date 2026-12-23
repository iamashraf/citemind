"""The checks make_server runs before it binds: a bad provider config refuses to start."""

import hmac
import re

from citemind.config import Provider
from citemind.provider.server import auth
from citemind.provider.server.ground import Gate
from citemind.provider.store import DocumentStore

LOOPBACK = ("127.0.0.1", "::1", "localhost")
NAME = re.compile(r"[a-z][a-z0-9_-]{0,19}")  # keeps "name:id@date#sN" under Synapse's 200 chars


def check(
    cfg: Provider,
    token: str,
    reloader: auth.TlsReloader | None,
    store: DocumentStore | None,
    write_token: str | None,
    embedding_model: str | None,
    gate: Gate | None,
    purge_token: str | None = None,
) -> None:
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
    if purge_token and store is None:
        raise ValueError("provider purge needs ingest: a store and a write token")
    if purge_token and any(
        hmac.compare_digest(purge_token.encode(), t.encode()) for t in (token, write_token or "")
    ):
        raise ValueError("provider purge token must differ from the read and write tokens")
    if (
        write_token
        and reloader is not None
        and (not cfg.write_allowed_san or set(cfg.write_allowed_san) & set(cfg.allowed_san))
    ):
        raise ValueError("provider.write_allowed_san is needed and must not overlap allowed_san")
    if (cfg.answerability is None) != (gate is None):
        raise ValueError("provider.answerability and the loaded gate go together")

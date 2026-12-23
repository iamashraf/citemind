"""The purge ledger: purges.json in the store dir, one record per purged id (contract rev 8).

It is written (fsync, atomic rename) before any destructive step, so a kill at any step is completed
on the next start, and it is replayed after a restore of the manifest or the blobs. A record holds
ids, request fields and counts: never text, and no text hash whatever the reason.
"""

import hashlib
import json
import re
from pathlib import Path

from citemind.provider.ingest_record import invalid
from citemind.provider.store_disk import _fsync_dir, _write_file

NAME = "purges.json"
REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
SHA = re.compile(r"[0-9a-f]{64}")
# written to the audit log as is: no space, no newline
WHO = re.compile(r"[A-Za-z0-9._@:+-]{1,128}")
REASONS = ("retention", "erasure", "legal", "mistake")
NO_RECORD = "0" * 64  # the host's expected_record_sha256 for an id this store never held
MAX_BODY = 4096
STORES = ("index", "text", "vectors", "derived", "cache", "backups")
MOVING = ("text", "vectors", "cache")  # hidden until the record is done


def _word(pattern: re.Pattern):
    return lambda v: isinstance(v, str) and bool(pattern.fullmatch(v))


FIELDS = {
    "purge_request_id": _word(REQUEST_ID),
    "expected_record_sha256": _word(SHA),
    "reason": lambda v: isinstance(v, str) and v in REASONS,
    "audit_id": _word(WHO),
    "approved_by": _word(WHO),
}


def parse(body: object) -> dict:
    """The request, or 422 invalid naming the first bad field. Null is not absent."""
    if not isinstance(body, dict):
        raise invalid("body")
    for key, ok in FIELDS.items():
        if not ok(body.get(key)):
            raise invalid(key)
    dry = body.get("dry_run", False)
    if type(dry) is not bool:
        raise invalid("dry_run")
    return {k: body[k] for k in FIELDS} | {"dry_run": dry}


def fingerprint(doc_id: str, req: dict) -> str:
    """What makes a retry the same request. Not dry_run (a dry run and the real purge share one
    purge_request_id), not expected_record_sha256 (a text hash must not be kept)."""
    keys = ("purge_request_id", "reason", "audit_id", "approved_by")
    fields = {"id": doc_id} | {k: req[k] for k in keys}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def load(root: Path) -> dict[str, dict]:
    path = root / NAME
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())["purges"]
    except ValueError, KeyError, TypeError:
        raise ValueError("the purge ledger is unreadable") from None


def save(root: Path, purges: dict[str, dict]) -> None:
    _write_file(root / NAME, json.dumps({"purges": purges}, sort_keys=True).encode())
    _fsync_dir(root)


def stores(rec: dict, source: bool = False) -> dict[str, str]:
    """No backups are made, so backups are erased from the start. source: the corpus .md of a
    seeded id is still on disk, so its text is hidden until the operator deletes it."""
    out = {s: "hidden" if s in MOVING and not rec["done"] else "erased" for s in STORES}
    return out | ({"text": "hidden"} if source else {})


def receipt(rec: dict, source: bool = False) -> dict:
    keys = ("purge_id", "id", "purge_request_id", "purged_at", "index_version")
    return {k: rec[k] for k in keys} | {"backups_expire_on": None, "stores": stores(rec, source)}


def gone(rec: dict, source: bool = False) -> dict:
    """The 410 body of GET /v1/documents/{id}."""
    keys = ("id", "purge_id", "purged_at", "index_version")
    return {"error": "purged"} | {k: rec[k] for k in keys} | {"stores": stores(rec, source)}

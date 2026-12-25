"""What a PUT body means: validation, the record and its hash. Pure functions, no files.

Ids: a PUT id is one Synapse id, [a-z][a-z0-9-]{0,40}, a strict subset of the contract path
pattern. Corpus ids with a folder, such as cards/fees, can be read, withdrawn and superseded,
never replaced.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime, timedelta

from citemind.provider.records import DocumentRecord
from citemind.provider.snapshot import Snapshot

DOC_ID = re.compile(
    r"[a-z0-9][a-z0-9-]{0,99}"
)  # the contract pattern; the id names <id>.md in the seed
DOC_ID_PATTERN = f"^{DOC_ID.pattern}$"  # anchored: a host may use re.search
RESERVED = ("index", "log", "readme")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")  # one shape: nothing hides by a stray space
DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
TITLE = re.compile(r"# \S.*\n\n\S")
RELATED = "\n# Related\n\n"
BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
MAX_LABELS, MAX_SUPERSEDES = 32, 16
MAX_TAGS, MAX_TAG_CHARS, MAX_TEXT_FIELD = 32, 64, 256
SPAN_BYTES = 512
BODY_SLACK = 16 * 1024  # the JSON around the text
JSON_ESCAPE = 6  # a control character in ASCII-escaped JSON is six bytes
HASHED = (
    "id", "text", "labels", "effective_date", "tags", "approved_by", "source", "supersedes",
    "keep_superseded",
)  # fmt: skip


class Rejected(Exception):
    """A per-document outcome with its HTTP status. Fixed names only, never document text."""

    def __init__(self, status: int, error: str, field: str | None = None):
        super().__init__(error)
        self.status, self.error, self.field = status, error, field


def invalid(field: str) -> Rejected:
    return Rejected(422, "invalid", field)


def valid_id(doc_id: str) -> bool:
    return bool(DOC_ID.fullmatch(doc_id)) and doc_id not in RESERVED


def max_body_bytes(max_document_bytes: int) -> int:
    """Room for a document of control characters sent as ASCII-escaped JSON."""
    return max_document_bytes * JSON_ESCAPE + BODY_SLACK


def max_spans(max_document_bytes: int) -> int:
    """Spans one document may split into: one per 512 bytes, so embed work per PUT is bounded."""
    return max(1, max_document_bytes // SPAN_BYTES)


# vectors a document may embed per span it may hold: its section and sub-spans
VECTORS_PER_SPAN = 4


def room_for(
    snap: Snapshot, gone: set[str], spans: int, vectors: int, caps: tuple[int, int]
) -> None:
    """413 when the store, less the documents in gone, plus these spans and vectors passes a cap."""
    held = sum(1 for s in snap.spans if s.doc_id not in gone)
    if held + spans > caps[0] or snap.vector_count(gone) + vectors > caps[1]:
        raise Rejected(413, "too_many_spans", "total")


def record_sha256(record: dict) -> str:
    """sha256 of the canonical JSON (sorted keys, no spaces, UTF-8, no ASCII escapes) of the
    hashed fields. Absent, null, empty-string and empty-list optionals are left out. Not the
    revision, not content_sha256."""
    fields = {
        k: record[k]
        for k in HASHED
        if record.get(k) not in (None, "", []) and record.get(k) is not False
    }
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _clean(value: object) -> bool:
    """A string that can be written out: no lone surrogates."""
    if not isinstance(value, str):
        return False
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return True


def named(known: Mapping[str, dict], own: str, targets: Iterable[str]) -> set[str]:
    """Ids that this record or one of its targets already names in a stored supersedes (E6 step 1,
    E4): an unrouted or corpus id stays a valid target while named, though no PUT can make it."""
    held = (known.get(each, {}) for each in (own, *targets))
    return {i for entry in held for i in entry.get("supersedes", ())}


def _ids(body: dict, own: str, known: Mapping[str, dict]) -> list[str]:
    found = body.get("supersedes", [])
    if not isinstance(found, list) or len(found) > MAX_SUPERSEDES or own in found:
        raise invalid("supersedes")
    stored = named(known, own, [i for i in found if isinstance(i, str)])
    if not all(_clean(i) and (valid_id(i) or i in known or i in stored) for i in found):
        raise invalid("supersedes")
    return sorted(set(found))


def _tags(body: dict) -> list[str]:
    tags = body.get("tags", [])
    if not isinstance(tags, list) or len(tags) > MAX_TAGS:
        raise invalid("tags")
    for tag in tags:
        if not (_clean(tag) and 0 < len(tag) <= MAX_TAG_CHARS):
            raise invalid("tags")
        if any(c.isspace() or c == "," for c in tag):
            raise invalid("tags")
    return sorted(set(tags))


def parse_put(
    doc_id: str,
    body: object,
    allowed: frozenset[str] | None,
    max_bytes: int,
    known: Mapping[str, dict] | None = None,
) -> dict:
    """The record a PUT body describes, or Rejected. Unknown fields are ignored (B1).

    known: the store's manifest, so supersedes may name a corpus id such as cards/fees, also
    after it was unrouted while a stored record names it.
    """
    if (known or {}).get(doc_id, {}).get("purged"):
        raise Rejected(409, "purged")  # E17 rev 8: whatever the content
    if not valid_id(doc_id):
        raise invalid("id")
    if not isinstance(body, dict):
        raise invalid("body")
    revision = body.get("revision", 1)
    if type(revision) is not int or revision < 1:
        raise invalid("revision")
    text = body.get("text")
    if not isinstance(text, str) or not _clean(text):
        raise invalid("text")
    raw = text.encode()
    if len(raw) > max_bytes:
        raise Rejected(413, "too_large", "text")
    if "\r" in text or text.startswith((BOM, "---")) or RELATED in text:
        raise invalid("text")  # LF only, no BOM, no front matter, no Related marker
    if not TITLE.match(text):  # a title, one blank line, then a paragraph
        raise invalid("text")
    labels = body.get("labels")
    if (
        not isinstance(labels, list)
        or not 0 < len(labels) <= MAX_LABELS
        or not all(_clean(x) and LABEL.fullmatch(x) for x in labels)
    ):
        raise invalid("labels")
    stamp = body.get("effective_date")
    try:
        if not _clean(stamp) or not DATE.fullmatch(stamp):
            raise ValueError
        day = date.fromisoformat(stamp)
    except ValueError:
        raise invalid("effective_date") from None
    if day > datetime.now(UTC).date() + timedelta(days=1):  # a day of slack for clock zones
        raise invalid("effective_date")
    extras = {}
    for key in ("approved_by", "source"):
        extras[key] = body.get(key, "")
        if not _clean(extras[key]) or len(extras[key]) > MAX_TEXT_FIELD:
            raise invalid(key)
    tags, supersedes = _tags(body), _ids(body, doc_id, known or {})
    keep = body.get("keep_superseded", False)
    if type(keep) is not bool or (keep and not supersedes):  # E6 step 1: a retain PUT names targets
        raise invalid("keep_superseded")
    content = hashlib.sha256(raw).hexdigest()
    if body.get("content_sha256") != content:
        raise Rejected(422, "sha_mismatch", "content_sha256")
    if allowed is not None and not set(labels) <= allowed:
        raise Rejected(403, "label_not_allowed", "labels")
    return {
        "id": doc_id, "revision": revision, "text": text, "labels": sorted(set(labels)),
        "effective_date": stamp, "tags": tags, "supersedes": supersedes, "keep_superseded": keep,
        "content_sha256": content, **extras,
    }  # fmt: skip


def to_record(
    rec: dict, superseded_by: str | None = None, valid_until: str | None = None
) -> DocumentRecord:
    """Labels are exactly the ones the host sent: nothing is inferred from the text."""
    return DocumentRecord(
        rec["id"], rec["text"], frozenset(rec["labels"]), rec["effective_date"],
        superseded_by, tuple(rec["tags"]), rec["revision"], valid_until,
    )  # fmt: skip


TOMBSTONES_PER_DOCUMENT = 10  # tombstones kept, per allowed document


def tomb_room(manifest: dict[str, dict], new: set[str], max_documents: int) -> None:
    gone = {i for i, e in manifest.items() if e["state"] == "withdrawn"}
    if len(gone | new) > TOMBSTONES_PER_DOCUMENT * max_documents:
        raise Rejected(413, "too_large", "documents")  # tombstones are final: capped


def room(manifest: dict[str, dict], doc_id: str, old: list[str], max_documents: int) -> None:
    live = {i for i, e in manifest.items() if e["state"] == "indexed"}
    if len((live - set(old)) | {doc_id}) > max_documents:
        raise Rejected(413, "too_large", "documents")
    tomb_room(manifest, set(old), max_documents)

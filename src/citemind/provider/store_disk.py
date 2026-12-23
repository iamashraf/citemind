"""The ingest dir on disk: blobs/<record_sha256>.json and manifest.json.

A write stores its blob, then replaces manifest.json atomically: that rename is the commit.
Before it the old manifest and every blob it names are intact, after it the new ones are, so a
kill at any step leaves a dir that loads. open() sweeps what a kill left behind.

Every file is written beside as *.tmp, fsynced, then renamed, and a blob that already exists is
never written again. Seed: a corpus document with superseded_by is stored as a final tombstone
(an old edition is withdrawn for good, I4), so a host PUT of that id is 409 withdrawn. Seeded
documents are revision 0, so a host's first PUT (revision 1 or more) applies.
"""

import contextlib
import fcntl
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from citemind.provider.ingest_record import RESERVED, record_sha256
from citemind.provider.records import DocumentRecord
from citemind.provider.snapshot import read_folder

ENTRY_KEYS = ("revision", "content_sha256", "labels", "effective_date", "tags", "supersedes")
KEPT = ("supersedes", "effective_date", "keep_superseded")
BLOB_KEYS = ("id", "text", "labels", "effective_date", "tags", "approved_by", "source")


def stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")  # a poll window never skips a write


def indexed(version: str) -> dict:
    """The manifest fields of a document that is live under this index version."""
    return {"state": "indexed", "updated_at": stamp(), "applied_index_version": version}


def tombstone(entry: dict | None, now: str, version: str) -> dict:
    """Final. An id that is already withdrawn keeps its first withdrawal.

    A retain record keeps what E17 needs to restore the editions it named after a route flap.
    """
    if entry and entry["state"] == "withdrawn":
        return entry
    kept = {k: entry[k] for k in KEPT} if entry and entry.get("keep_superseded") else {}
    if (
        entry and "record_sha256" in entry
    ):  # what a purge's expected_record_sha256 is checked against
        kept["record_sha256"] = entry["record_sha256"]
    return kept | {
        "revision": entry["revision"] if entry else 0, "state": "withdrawn",
        "withdrawn_at": now, "updated_at": now, "withdrawn_index_version": version,
    }  # fmt: skip


def _write_tmp(tmp: Path, data: bytes) -> None:
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # only this user reads text
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _write_file(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    _write_tmp(tmp, data)
    os.replace(tmp, path)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Disk:
    def __init__(self, root: Path, step: Callable[[str], None]):
        self.root, self.step = root, step
        self.blobs = root / "blobs"
        self.manifest_path = root / "manifest.json"
        self._lockfile = None

    def open(self) -> dict | None:
        """Take the dir (one process only), sweep a half-written manifest, read the manifest."""
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.blobs.mkdir(mode=0o700, exist_ok=True)
        self._lockfile = (self.root / ".lock").open("a")
        try:
            fcntl.flock(self._lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lockfile.close()
            raise ValueError("the ingest dir is in use by another process") from None
        (self.root / "manifest.tmp").unlink(missing_ok=True)
        if not self.manifest_path.exists():
            return None
        return json.loads(self.manifest_path.read_text())

    def close(self) -> None:
        if self._lockfile:
            self._lockfile.close()  # closing releases the flock

    def put_blob(self, name: str, body: dict) -> None:
        if not (self.blobs / name).exists():  # content-addressed: the name says what it holds
            _write_file(self.blobs / name, json.dumps(body).encode())
            _fsync_dir(self.blobs)  # the manifest must never name a blob whose entry was lost
        self.step("blob")

    def drop_blob(self, name: str) -> None:
        (self.blobs / name).unlink(missing_ok=True)

    def save(self, manifest: dict) -> None:
        """Write the manifest beside, then rename it over the old one: the commit."""
        tmp = self.root / "manifest.tmp"
        _write_tmp(tmp, json.dumps(manifest, sort_keys=True).encode())
        self.step("manifest")
        os.replace(tmp, self.manifest_path)
        with contextlib.suppress(OSError):  # committed either way: never undo it
            _fsync_dir(self.root)

    def gc(self, manifest: dict) -> None:
        """Delete every blob the manifest does not name: replaced and withdrawn text goes."""
        keep = {e["blob"] for e in manifest.values() if "blob" in e}
        for blob in self.blobs.iterdir():
            if blob.name not in keep:
                blob.unlink(missing_ok=True)

    def record(self, doc_id: str, entry: dict) -> DocumentRecord:
        data = json.loads((self.blobs / entry["blob"]).read_bytes())
        return DocumentRecord(
            doc_id, data["text"], frozenset(data["labels"]), data["effective_date"],
            entry.get("superseded_by"), tuple(data["tags"]), entry["revision"],
            entry.get("valid_until"),
        )  # fmt: skip

    def seed(self, corpus: Path | None) -> tuple[dict, list[tuple[str, str]]]:
        """First start: the manifest of the corpus (not yet saved) and the documents skipped.

        The corpus is only read. Tombstone versions are filled in by the caller.
        """
        if corpus is not None and not corpus.is_dir():
            raise ValueError("corpus.path is not a directory")
        records, skipped = read_folder(corpus) if corpus else ([], [])
        manifest: dict[str, dict] = {}
        now = stamp()
        for r in records:
            if r.id.rsplit("/", 1)[-1].lower() in RESERVED:
                skipped.append((r.id, "reserved_name"))
            elif r.superseded_by:
                manifest[r.id] = tombstone(None, now, "")
            else:
                body = {
                    "id": r.id, "text": r.text, "labels": sorted(r.labels),
                    "effective_date": r.effective_date, "tags": sorted(set(r.tags)),
                }  # fmt: skip
                sha = record_sha256(body)
                _write_file(self.blobs / f"{sha}.json", json.dumps(body).encode())
                manifest[r.id] = {
                    "revision": 0, "state": "indexed", "content_sha256": r.content_sha256,
                    "labels": body["labels"], "tags": body["tags"], "supersedes": [],
                    "effective_date": r.effective_date, "record_sha256": sha,
                    "updated_at": now, "blob": f"{sha}.json",
                }  # fmt: skip
        _fsync_dir(self.blobs)  # before the manifest that names them is saved
        return manifest, skipped

"""The ingest dir on disk: blobs/<record_sha256>.json and manifest.json.

A write stores its blob, then replaces manifest.json atomically: that rename is the commit.
Before it the old manifest and every blob it names are intact, after it the new ones are, so a
kill at any step leaves a dir that loads. open() sweeps what a kill left behind.
"""

import contextlib
import fcntl
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from citemind.provider.ingest_record import record_sha256
from citemind.provider.records import DocumentRecord
from citemind.provider.snapshot import read_folder


def stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_file(path: Path, data: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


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
        self.blobs.mkdir(parents=True, exist_ok=True)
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
        _write_file(self.blobs / name, json.dumps(body).encode())
        _fsync_dir(self.blobs)  # the manifest must never name a blob whose entry was lost
        self.step("blob")

    def drop_blob(self, name: str) -> None:
        (self.blobs / name).unlink(missing_ok=True)

    def save(self, manifest: dict) -> None:
        """Write the manifest beside, then rename it over the old one: the commit."""
        tmp = self.root / "manifest.tmp"
        _write_file(tmp, json.dumps(manifest, sort_keys=True).encode())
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
            data.get("superseded_by"), tuple(data["tags"]), entry["revision"],
        )  # fmt: skip

    def seed(self, corpus: Path | None) -> dict:
        """First start: the corpus documents become revision 1. The corpus is only read."""
        manifest: dict[str, dict] = {}
        records, _ = read_folder(corpus) if corpus and corpus.is_dir() else ([], [])
        for r in records:
            body = {
                "id": r.id, "text": r.text, "labels": sorted(r.labels),
                "effective_date": r.effective_date, "tags": sorted(set(r.tags)),
                "superseded_by": r.superseded_by,  # an old edition is never served as current
            }  # fmt: skip
            sha = record_sha256(body)
            _write_file(self.blobs / f"{sha}.json", json.dumps(body).encode())
            manifest[r.id] = {
                "revision": 1, "state": "indexed", "content_sha256": r.content_sha256,
                "labels": body["labels"], "tags": body["tags"], "supersedes": [],
                "effective_date": r.effective_date, "record_sha256": sha,
                "updated_at": stamp(), "blob": f"{sha}.json",
            }  # fmt: skip
        self.save(manifest)
        return manifest

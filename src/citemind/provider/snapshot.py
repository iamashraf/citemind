"""An immutable searchable view of the corpus, built once and swapped by one assignment."""

import hashlib
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from citemind.llm import Embedder
from citemind.provider.adapter_synapse import parse_document
from citemind.provider.records import DocumentRecord
from citemind.provider.spans import Span, in_view, is_iso_date, split_spans

log = logging.getLogger("citemind.provider")
BATCH = 32


@dataclass(frozen=True, eq=False)
class Snapshot:
    spans: tuple[Span, ...]
    vectors: np.ndarray  # one unit row per span, read-only
    index_version: str
    skipped: tuple[tuple[str, str], ...] = ()  # (document id, reason): never indexed, never served

    def search(
        self,
        query_vector,
        labels: frozenset[str],
        k: int,
        include_superseded: bool = False,
        as_of: str | None = None,
    ) -> list[tuple[Span, float]]:
        """Top k visible spans. Visibility is decided before ranking: a span with no labels is
        invisible, one with a label the caller lacks is invisible, and an edition outside the
        request's view (E9 to E11) never ranks: by default that is every superseded one."""
        visible = [
            i
            for i, s in enumerate(self.spans)
            if s.labels
            and s.labels <= labels
            and in_view(s.effective_date, s.superseded_by, s.valid_until, include_superseded, as_of)
        ]
        if not visible or k <= 0:
            return []
        scores = self.vectors[visible] @ _unit(np.asarray(query_vector, dtype=np.float32))
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.spans[visible[i]], float(scores[i])) for i in top]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _version(spans: list[Span], model: str) -> str:
    digest = hashlib.sha256(model.encode())
    for s in spans:
        fields = (
            s.doc_id,
            str(s.n),
            s.title,
            " > ".join(s.heading_path),
            s.text,
            ",".join(sorted(s.labels)),
            s.effective_date,
            s.superseded_by or "",
            s.valid_until or "",
        )
        digest.update("\0".join(fields).encode() + b"\0\0")
    return digest.hexdigest()


def _load(doc_id: str, raw: str) -> tuple[DocumentRecord | None, str]:
    """The record, or None and why. A bad date would make Synapse reject the whole reply."""
    if raw.startswith(("\N{ZERO WIDTH NO-BREAK SPACE}", "---\r\n")):  # the reader needs LF, no BOM
        return None, "bom_or_crlf"
    record = parse_document(doc_id, raw)
    if record is None:
        return None, "no_readable_front_matter"
    if not is_iso_date(record.effective_date):
        return None, "bad_effective_date"
    return record, ""


def read_folder(folder: Path) -> tuple[list[DocumentRecord], list[tuple[str, str]]]:
    """The readable documents of a folder, and (id, reason) for each one that is not."""
    records: list[DocumentRecord] = []
    skipped: list[tuple[str, str]] = []
    root = folder.resolve()
    for file in sorted(folder.rglob("*.md")):
        rel = file.relative_to(folder)
        if any(p.startswith(".") for p in rel.parts):
            continue
        doc_id = rel.with_suffix("").as_posix()
        record, reason = None, "outside_corpus"  # a symlink out of the folder
        if file.resolve().is_relative_to(root):
            # no newline translation: spans stay verbatim
            record, reason = _load(doc_id, file.read_bytes().decode())
        if record:
            records.append(record)
        else:
            skipped.append((doc_id, reason))
            log.warning("skipped document %s: %s", doc_id, reason)  # the id only, never text
    return records, skipped


def embed_spans(
    spans: list[Span],
    embedder: Embedder,
    known: Mapping[str, np.ndarray] | None = None,
    timeout: float | None = None,
) -> np.ndarray:
    """One unit row per span. A span whose embed_text is in known costs no call.

    timeout is one budget for all the batches, not one per batch: TimeoutError when it is spent.
    """
    known = known or {}
    todo = list(dict.fromkeys(s.embed_text for s in spans if s.embed_text not in known))
    end = None if timeout is None else time.monotonic() + timeout
    rows = []
    for i in range(0, len(todo), BATCH):
        left = None if end is None else end - time.monotonic()
        if left is not None and left <= 0:
            raise TimeoutError
        rows += embedder.embed(todo[i : i + BATCH], left)
    fresh = dict(zip(todo, _unit(np.array(rows, dtype=np.float32)) if rows else [], strict=True))
    found = [known[s.embed_text] if s.embed_text in known else fresh[s.embed_text] for s in spans]
    return np.stack(found) if found else np.zeros((0, 0), np.float32)


def snapshot_of(
    records: list[DocumentRecord],
    embedder: Embedder,
    skipped: list[tuple[str, str]] | None = None,
    max_total_spans: int | None = None,
) -> Snapshot:
    spans = [s for r in sorted(records, key=lambda r: r.id) for s in split_spans(r)]
    if max_total_spans is not None and len(spans) > max_total_spans:  # before any embedding
        raise ValueError(
            f"the corpus has {len(spans)} spans: over limits.max_total_spans ({max_total_spans})"
        )
    vectors = embed_spans(spans, embedder)
    vectors.flags.writeable = False
    return Snapshot(tuple(spans), vectors, _version(spans, embedder.model), tuple(skipped or ()))


def build_snapshot(
    folder: Path, embedder: Embedder, max_total_spans: int | None = None
) -> Snapshot:
    records, skipped = read_folder(folder)
    return snapshot_of(records, embedder, skipped, max_total_spans)


def derive(
    old: Snapshot,
    drop: frozenset[str],
    spans: list[Span],
    vectors: np.ndarray,
    model: str,
    retire: Mapping[str, tuple[str, str]] | None = None,
) -> Snapshot:
    """The next snapshot: old without the documents in drop, plus these spans. retire maps a
    document to its (superseded_by, valid_until): its spans stay, with their vectors. Built
    beside the old one, which stays valid for every reader that holds it."""
    retire = retire or {}
    rows = [
        (replace(s, superseded_by=retire[s.doc_id][0], valid_until=retire[s.doc_id][1])
         if s.doc_id in retire else s, old.vectors[i])
        for i, s in enumerate(old.spans) if s.doc_id not in drop
    ]  # fmt: skip
    rows += list(zip(spans, vectors, strict=True))
    rows.sort(key=lambda r: (r[0].doc_id, r[0].n))
    merged = np.stack([v for _, v in rows]) if rows else np.zeros((0, 0), np.float32)
    merged.flags.writeable = False
    ordered = [s for s, _ in rows]
    return Snapshot(tuple(ordered), merged, _version(ordered, model), old.skipped)

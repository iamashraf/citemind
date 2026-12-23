"""An immutable searchable view of the corpus, built once and swapped by one assignment."""

import hashlib
import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from citemind.llm import Embedder
from citemind.provider.adapter_synapse import parse_document
from citemind.provider.records import DocumentRecord
from citemind.provider.spans import Span, in_view, is_iso_date, split_spans
from citemind.provider.subspans import SCHEME

log = logging.getLogger("citemind.provider")
BATCH = 32


class Vectors(NamedTuple):
    section: np.ndarray  # one unit row per span
    sub: np.ndarray  # one unit row per sub-span text
    owner: np.ndarray  # for each sub row, the index of its span


NO_VECTORS = Vectors(np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32), np.zeros(0, int))


@dataclass(frozen=True, eq=False)
class Snapshot:
    spans: tuple[Span, ...]
    vectors: np.ndarray  # one unit row per span, read-only
    index_version: str
    skipped: tuple[tuple[str, str], ...] = ()  # (document id, reason): never indexed, never served
    sub_vectors: np.ndarray = field(default_factory=lambda: NO_VECTORS.sub)  # per sub-span
    sub_owner: np.ndarray = field(default_factory=lambda: NO_VECTORS.owner)  # span index

    def __post_init__(self):
        for each in (self.vectors, self.sub_vectors, self.sub_owner):
            each.flags.writeable = False

    def vector_count(self, gone: frozenset[str] | set[str] = frozenset()) -> int:
        """Section and sub-span vectors held, less those of the documents in gone."""
        out = np.array([s.doc_id in gone for s in self.spans], dtype=bool)
        return int((~out).sum() + (~out[self.sub_owner]).sum())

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
        query = _unit(np.asarray(query_vector, dtype=np.float32))
        scores = self.vectors[visible] @ query
        if len(self.sub_owner):  # a span scores its best vector: evidence is still the whole span
            best = np.full(len(self.spans), -np.inf, np.float32)
            np.maximum.at(best, self.sub_owner, self.sub_vectors @ query)
            scores = np.maximum(scores, best[visible])
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.spans[visible[i]], float(scores[i])) for i in top]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _version(spans: list[Span], model: str) -> str:
    digest = hashlib.sha256(f"{SCHEME}\0{model}".encode())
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


def embed_texts(spans: Iterable[Span]) -> list[str]:
    """Every text embedded for these spans: each section, then each of its sub-spans."""
    return [t for s in spans for t in (s.embed_text, *s.sub_embed_texts)]


def embed_spans(
    spans: list[Span],
    embedder: Embedder,
    known: Mapping[str, np.ndarray] | None = None,
    timeout: float | None = None,
) -> Vectors:
    """The section and sub-span rows of these spans. A text that is in known costs no call.

    timeout is one budget for all the batches, not one per batch: TimeoutError when it is spent.
    """
    known = known or {}
    todo = list(dict.fromkeys(t for t in embed_texts(spans) if t not in known))
    end = None if timeout is None else time.monotonic() + timeout
    rows = []
    for i in range(0, len(todo), BATCH):
        left = None if end is None else end - time.monotonic()
        if left is not None and left <= 0:
            raise TimeoutError
        rows += embedder.embed(todo[i : i + BATCH], left)
    fresh = dict(zip(todo, _unit(np.array(rows, dtype=np.float32)) if rows else [], strict=True))
    row = known | fresh
    section = _rows([row[s.embed_text] for s in spans])
    owned = [(i, row[t]) for i, s in enumerate(spans) for t in s.sub_embed_texts]
    return Vectors(section, _rows([v for _, v in owned]), np.array([i for i, _ in owned], int))


def embed_document(
    snap: Snapshot, doc_id: str, spans: list[Span], embedder: Embedder, timeout: float
) -> Vectors:
    """The rows of a new edition of doc_id: only the text the old edition lacks costs a call."""
    known = {}
    for i, s in enumerate(snap.spans):
        if s.doc_id == doc_id:
            known[s.embed_text] = snap.vectors[i]
            known |= dict(
                zip(s.sub_embed_texts, snap.sub_vectors[snap.sub_owner == i], strict=True)
            )
    return embed_spans(spans, embedder, known, timeout)


def _rows(parts: list[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts if len(p)]
    return np.stack(parts) if parts else np.zeros((0, 0), np.float32)


def snapshot_of(
    records: list[DocumentRecord],
    embedder: Embedder,
    skipped: list[tuple[str, str]] | None = None,
    max_total_spans: int | None = None,
    max_total_vectors: int | None = None,
) -> Snapshot:
    spans = [s for r in sorted(records, key=lambda r: r.id) for s in split_spans(r)]
    if max_total_spans is not None and len(spans) > max_total_spans:  # before any embedding
        raise ValueError(
            f"the corpus has {len(spans)} spans: over limits.max_total_spans ({max_total_spans})"
        )
    count = len(embed_texts(spans))
    if max_total_vectors is not None and count > max_total_vectors:
        raise ValueError(
            f"the corpus has {count} vectors: over limits.max_total_vectors ({max_total_vectors})"
        )
    vectors = embed_spans(spans, embedder)
    version = _version(spans, embedder.model)
    return Snapshot(tuple(spans), vectors.section, version, tuple(skipped or ()), *vectors[1:])


def build_snapshot(
    folder: Path,
    embedder: Embedder,
    max_total_spans: int | None = None,
    max_total_vectors: int | None = None,
) -> Snapshot:
    records, skipped = read_folder(folder)
    return snapshot_of(records, embedder, skipped, max_total_spans, max_total_vectors)


def derive(
    old: Snapshot,
    drop: frozenset[str],
    spans: list[Span],
    vectors: Vectors,
    model: str,
    retire: Mapping[str, tuple[str, str]] | None = None,
) -> Snapshot:
    """The next snapshot: old without the documents in drop, plus these spans. retire maps a
    document to its (superseded_by, valid_until): its spans stay, with their section and sub-span
    vectors. Built beside the old one, which stays valid for every reader that holds it."""
    retire = retire or {}
    keep = np.array([i for i, s in enumerate(old.spans) if s.doc_id not in drop], dtype=int)
    held = [
        replace(s, superseded_by=retire[s.doc_id][0], valid_until=retire[s.doc_id][1])
        if s.doc_id in retire
        else s
        for s in (old.spans[i] for i in keep)
    ] + spans
    order = sorted(range(len(held)), key=lambda i: (held[i].doc_id, held[i].n))
    place = np.empty(len(held), int)  # where each span lands once sorted
    place[order] = np.arange(len(held))
    moved = np.full(len(old.spans), -1)
    moved[keep] = np.arange(len(keep))
    from_old = moved[old.sub_owner] >= 0
    owner = np.concatenate([moved[old.sub_owner][from_old], vectors.owner + len(keep)])
    section = _rows([*old.vectors[keep], *vectors.section])[order]
    sub = _rows([*old.sub_vectors[from_old], *vectors.sub])
    ordered = [held[i] for i in order]
    return Snapshot(
        tuple(ordered), section, _version(ordered, model), old.skipped, sub, place[owner]
    )

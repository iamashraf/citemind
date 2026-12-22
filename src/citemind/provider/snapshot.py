"""An immutable searchable view of the corpus, built once and swapped by one assignment."""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from citemind.llm import Embedder
from citemind.provider.adapter_synapse import parse_document
from citemind.provider.records import DocumentRecord
from citemind.provider.spans import Span, is_iso_date, split_spans

log = logging.getLogger("citemind.provider")
BATCH = 32


@dataclass(frozen=True, eq=False)
class Snapshot:
    spans: tuple[Span, ...]
    vectors: np.ndarray  # one unit row per span, read-only
    index_version: str
    skipped: tuple[tuple[str, str], ...] = ()  # (document id, reason): never indexed, never served

    def search(self, query_vector, labels: frozenset[str], k: int) -> list[tuple[Span, float]]:
        """Top k visible spans. Visibility is decided before ranking: a span with no labels is
        invisible, one with a label the caller lacks is invisible, a superseded one never ranks."""
        visible = [
            i
            for i, s in enumerate(self.spans)
            if s.labels and s.labels <= labels and not s.superseded_by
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
            s.text,
            ",".join(sorted(s.labels)),
            s.effective_date,
            s.superseded_by or "",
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


def build_snapshot(folder: Path, embedder: Embedder) -> Snapshot:
    spans: list[Span] = []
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
            spans += split_spans(record)
        else:
            skipped.append((doc_id, reason))
            log.warning("skipped document %s: %s", doc_id, reason)  # the id only, never text
    texts = [s.embed_text for s in spans]
    rows = [v for i in range(0, len(texts), BATCH) for v in embedder.embed(texts[i : i + BATCH])]
    vectors = _unit(np.array(rows, dtype=np.float32)) if rows else np.zeros((0, 0), np.float32)
    vectors.flags.writeable = False
    return Snapshot(tuple(spans), vectors, _version(spans, embedder.model), tuple(skipped))

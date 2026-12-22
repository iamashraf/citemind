"""Embed chunks into a local vector file and retrieve them by cosine similarity."""

import hashlib
from pathlib import Path

import numpy as np

from citemind.corpus import Chunk, read_chunks
from citemind.llm import Embedder

CHUNKS_PATH = Path("data/corpus/chunks.jsonl")
INDEX_PATH = Path("data/corpus/index.npz")
BATCH = 32


def _fingerprint(chunks_path: Path, model: str) -> str:
    return hashlib.sha256(chunks_path.read_bytes() + model.encode()).hexdigest()


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def build_index(
    embedder: Embedder, chunks_path: Path = CHUNKS_PATH, index_path: Path = INDEX_PATH
) -> bool:
    """Embed all chunks unless the saved index is current. Returns True if it rebuilt."""
    digest = _fingerprint(chunks_path, embedder.model)
    if index_path.exists() and str(np.load(index_path)["hash"]) == digest:
        return False
    chunks = read_chunks(chunks_path)
    texts = [c.text for c in chunks]
    vectors = [v for i in range(0, len(texts), BATCH) for v in embedder.embed(texts[i : i + BATCH])]
    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        index_path,
        vectors=_unit(np.array(vectors, dtype=np.float32)),
        ids=np.array([c.chunk_id for c in chunks]),
        hash=digest,
    )
    return True


def retrieve(
    question: str,
    k: int,
    embedder: Embedder,
    chunks_path: Path = CHUNKS_PATH,
    index_path: Path = INDEX_PATH,
) -> list[tuple[Chunk, float]]:
    """Top-k chunks with cosine scores, rebuilding the index first if it is stale."""
    build_index(embedder, chunks_path, index_path)
    saved = np.load(index_path)
    query = _unit(np.array(embedder.embed([question])[0], dtype=np.float32))
    scores = saved["vectors"] @ query
    by_id = {c.chunk_id: c for c in read_chunks(chunks_path)}
    top = np.argsort(-scores)[:k]
    return [(by_id[str(saved["ids"][i])], float(scores[i])) for i in top]

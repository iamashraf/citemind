"""Embedding vectors kept on disk, so a restart embeds only the spans that changed.

The file holds a model name, sha256 keys and float32 rows. It holds no document text, and it is
never read as evidence: a span's text always comes from the stored document. A missing, damaged
or foreign-model file is an empty cache.
"""

import hashlib
import io
import logging
import threading
import unicodedata
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from citemind.llm import Embedder
from citemind.provider.store_disk import _write_file

log = logging.getLogger("citemind.provider")


class CachedEmbedder:
    def __init__(self, inner: Embedder, path: Path):
        self.inner, self.model, self.path = inner, inner.model, path
        self._lock = threading.Lock()
        self._rows: dict[str, np.ndarray] = self._load()
        self._dirty = False

    def key(self, text: str) -> str:
        return hashlib.sha256(
            f"{self.model}\0{unicodedata.normalize('NFC', text)}".encode()
        ).hexdigest()

    def _load(self) -> dict[str, np.ndarray]:
        if not self.path.exists():
            return {}
        try:
            with np.load(self.path, allow_pickle=False) as data:
                model, keys, rows = str(data["model"]), data["keys"], data["vectors"]
            if model != self.model or keys.ndim != 1 or rows.ndim != 2 or len(keys) != len(rows):
                raise ValueError("wrong model or shape")
            if keys.dtype.kind != "U" or not np.isfinite(rows).all():
                raise ValueError("bad contents")
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as err:
            log.warning("vector cache %s ignored: %s", self.path.name, type(err).__name__)
            return {}
        return dict(zip(keys.tolist(), rows.astype(np.float32), strict=True))

    def embed(self, texts: list[str], timeout: float | None = None) -> list[list[float]]:
        keys = [self.key(t) for t in texts]
        with self._lock:
            held = {k: self._rows[k] for k in keys if k in self._rows}
        miss = {k: t for k, t in zip(keys, texts, strict=True) if k not in held}
        if miss:
            fresh = dict(zip(miss, self.inner.embed(list(miss.values()), timeout), strict=True))
            with self._lock:
                self._add(fresh)
            held |= {k: np.asarray(v, dtype=np.float32) for k, v in fresh.items()}
        return [held[k].tolist() for k in keys]  # never re-read: a purge may prune between

    def _add(self, fresh: dict[str, list[float]]) -> None:
        rows = {k: np.asarray(v, dtype=np.float32) for k, v in fresh.items()}
        dims = {r.shape for r in rows.values()} | {r.shape for r in self._rows.values()}
        if len(dims) > 1:  # a model whose width changed: the old rows are useless
            self._rows.clear()
        self._rows |= rows
        self._dirty = True

    def stale(self, live: Iterable[str]) -> int:
        """Rows that save(live) would drop."""
        keep = {self.key(t) for t in live}
        with self._lock:
            return len(self._rows.keys() - keep)

    def save(self, live: Iterable[str] | None = None) -> bool:
        """Write the cache atomically. live: the texts still in use, others are dropped.

        A failed write is logged and returns False: the cache is only a speed-up, but a purge
        must know its vectors are gone.
        """
        with self._lock:
            if live is not None:
                keep = {self.key(t) for t in live}
                if len(keep & self._rows.keys()) != len(self._rows):
                    self._rows = {k: v for k, v in self._rows.items() if k in keep}
                    self._dirty = True
            if not self._dirty:
                return True
            buf = io.BytesIO()
            np.savez(
                buf,
                model=np.array(self.model),
                keys=np.array(list(self._rows), dtype="U64"),
                vectors=np.stack(list(self._rows.values())) if self._rows else np.zeros((0, 0)),
            )
            try:
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _write_file(self.path, buf.getvalue())
            except OSError as err:
                log.warning("vector cache not saved: %s", type(err).__name__)
                return False
            self._dirty = False
            return True

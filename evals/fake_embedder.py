"""A deterministic stand-in for the embedder, for CI: hashed bag of words, unit length.

Its scores are not comparable with nomic-embed-text, so a fake run only proves the plumbing.
"""

import re
import zlib

import numpy as np

DIM = 512


class FakeEmbedder:
    model = "fake-hash-bow"

    def embed(self, texts: list[str], timeout: float | None = None) -> list[list[float]]:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in zip(out, texts, strict=True):
            for word in re.findall(r"[a-z0-9£%.]+", text.lower()):
                row[zlib.crc32(word.encode()) % DIM] += 1.0
            row /= max(float(np.linalg.norm(row)), 1e-12)
        return out.tolist()

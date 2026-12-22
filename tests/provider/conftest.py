import re
import zlib

import pytest


class BagEmbedder:
    """Hashes each word into one of 64 axes: shared words mean similar vectors."""

    model = "fake-bag"

    def embed(self, texts, timeout=None):
        out = []
        for t in texts:
            v = [0.01] * 64
            for w in re.findall(r"\w+", t.lower()):
                v[zlib.crc32(w.encode()) % 64] += 1.0
            out.append(v)
        return out


@pytest.fixture
def embedder():
    return BagEmbedder()


@pytest.fixture
def write_docs(tmp_path):
    def write(files: dict[str, str]):
        for rel, text in files.items():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text)
        return tmp_path

    return write


@pytest.fixture
def doc():
    def make(title="Fees", body="Intro text.", audience="public", extra="", date="2026-01-01"):
        head = f"---\naudience: {audience}\neffective_date: {date}\n{extra}---\n"
        return f"{head}# {title}\n\n{body}\n"

    return make

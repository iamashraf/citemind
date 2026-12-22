import hashlib
import re
import zlib

import pytest

from citemind.provider.store import DocumentStore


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


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def put_body():
    """A valid PUT body; keyword arguments override fields."""

    def make(text="# Card fees\n\nThe late payment fee is £12.\n", **over):
        body = {
            "text": text, "labels": ["public", "verified"], "effective_date": "2026-01-01",
            "content_sha256": sha(text),
        }  # fmt: skip
        return {**body, **over}

    return make


@pytest.fixture
def make_store(tmp_path, embedder):
    """make_store(**kw) starts a DocumentStore in tmp_path/ingest; call again to restart it."""
    opened = []

    def make(name="ingest", emb=None, **kw):
        store = DocumentStore(tmp_path / name, emb or embedder, **kw)
        store.start()
        opened.append(store)
        return store

    yield make
    for store in opened:
        store.close()


class CountingEmbedder:
    """Wraps an embedder and records every text it is asked to embed."""

    def __init__(self, inner):
        self.inner, self.model, self.texts = inner, inner.model, []

    def embed(self, texts, timeout=None):
        self.texts += texts
        return self.inner.embed(texts, timeout)


@pytest.fixture
def counting(embedder):
    return CountingEmbedder(embedder)

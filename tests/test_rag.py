import numpy as np

from memo import rag
from memo.corpus import Chunk, write_chunks

WORDS = ["apple", "banana", "cherry"]


class FakeEmbedder:
    """One axis per word: a text embeds to the counts of each word in it."""

    def __init__(self, model="fake-embed"):
        self.model = model
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[float(t.count(w)) + 0.01 for w in WORDS] for t in texts]


def make_chunks(path, texts):
    write_chunks([Chunk(f"c_{i}", f"CH {i}", i, t) for i, t in enumerate(texts)], path)


def test_retrieve_ranks_by_cosine(tmp_path):
    chunks, index = tmp_path / "chunks.jsonl", tmp_path / "index.npz"
    make_chunks(chunks, ["apple apple", "banana banana", "cherry"])
    hits = rag.retrieve("banana", 2, FakeEmbedder(), chunks, index)
    assert hits[0][0].chunk_id == "c_1"
    assert hits[0][1] > hits[1][1] and hits[0][1] <= 1.0
    assert hits[0][0].chapter == "CH 1"


def test_index_reused_until_chunks_or_model_change(tmp_path):
    chunks, index = tmp_path / "chunks.jsonl", tmp_path / "index.npz"
    make_chunks(chunks, ["apple", "banana"])
    emb = FakeEmbedder()
    assert rag.build_index(emb, chunks, index) is True
    assert rag.build_index(emb, chunks, index) is False
    assert rag.build_index(FakeEmbedder("other"), chunks, index) is True
    make_chunks(chunks, ["apple", "banana", "cherry"])
    assert rag.build_index(FakeEmbedder("other"), chunks, index) is True
    assert list(np.load(index)["ids"]) == ["c_0", "c_1", "c_2"]


def test_embeds_in_batches(tmp_path):
    chunks, index = tmp_path / "chunks.jsonl", tmp_path / "index.npz"
    make_chunks(chunks, ["apple"] * (rag.BATCH + 1))
    emb = FakeEmbedder()
    rag.build_index(emb, chunks, index)
    assert emb.calls == 2

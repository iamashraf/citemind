import numpy as np

from citemind import rag
from citemind.corpus import Chunk, write_chunks
from fakes import FakeEmbedder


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

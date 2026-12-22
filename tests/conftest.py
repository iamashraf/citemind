import pytest

from citemind import ask
from citemind.corpus import Chunk, write_chunks


@pytest.fixture
def project(tmp_path, monkeypatch):
    chunks = tmp_path / "chunks.jsonl"
    texts = ["apple", "cherry"]
    write_chunks([Chunk(f"c_{i}", f"CH {i}", i, t) for i, t in enumerate(texts)], chunks)
    monkeypatch.setattr(ask, "CHUNKS_PATH", chunks)
    monkeypatch.setattr(ask, "INDEX_PATH", tmp_path / "index.npz")
    monkeypatch.setattr(ask, "QA_PATH", tmp_path / "final.jsonl")
    monkeypatch.setattr(ask, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(ask, "RAG_PROMPT", tmp_path / "rag.txt")
    monkeypatch.setattr(ask, "list_ollama_models", lambda: [])  # tests never reach Ollama
    (tmp_path / "rag.txt").write_text("system prompt")
    return tmp_path

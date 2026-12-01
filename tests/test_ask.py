import json

import pytest

from memo import ask
from memo.ask import Mode, ModeUnavailable
from memo.config import load_config
from memo.corpus import Chunk, write_chunks
from test_rag import FakeEmbedder


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.messages = None

    def chat(self, messages, json_mode=False, **opts):
        self.messages = messages
        return " The cherry. "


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
    (tmp_path / "rag.txt").write_text("system prompt")
    return tmp_path


CFG = load_config()


def test_rag_answer_shape(project):
    llm = FakeLLM()
    result = ask.answer("cherry?", "rag", CFG, llm=llm, embedder=FakeEmbedder())
    assert result["answer"] == "The cherry."
    assert result["mode"] == "rag" and result["model_calls"] == 1
    assert result["latency_ms"] >= 0
    assert result["trace"][0]["chunk_id"] == "c_1" and result["trace"][0]["chapter"] == "CH 1"
    assert "Question: cherry?" in llm.messages[1]["content"]
    assert llm.messages[0]["content"] == "system prompt"


def test_unbuilt_modes_raise(project):
    for mode in (Mode.MEMORY, Mode.MEME, Mode.COMPARE):
        with pytest.raises(ModeUnavailable) as err:
            ask.answer("q", mode, CFG, llm=FakeLLM(), embedder=FakeEmbedder())
        assert err.value.reason


def test_available_modes(project):
    modes = ask.available_modes()
    assert modes["rag"] == {"enabled": True, "reason": ""}
    assert not modes["memory"]["enabled"] and modes["memory"]["reason"] == "no trained Memory yet"
    assert set(modes) == {"rag", "memory", "meme", "compare"}


def test_status(project, monkeypatch):
    monkeypatch.setattr(ask, "list_ollama_models", lambda: ["memo-memory:latest"])
    (project / "final.jsonl").write_text('{"q": 1}\n{"q": 2}\n')
    run = project / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"recall": 0.8}))
    assert ask.status(CFG) == {
        "chunks": 2,
        "qa_pairs": 2,
        "latest_run": {"run": "r1", "recall": 0.8},
        "memory_in_ollama": True,
    }

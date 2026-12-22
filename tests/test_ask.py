import json

import pytest

from citemind import ask
from citemind.ask import Mode, ModeUnavailable
from citemind.config import load_config
from fakes import FakeEmbedder, FakeLLM, FnLLM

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


def test_unbuilt_modes_raise(project, monkeypatch):
    monkeypatch.setattr(ask, "list_ollama_models", lambda: [])
    for mode in (Mode.MEMORY, Mode.MEME, Mode.COMPARE):
        with pytest.raises(ModeUnavailable) as err:
            ask.answer("q", mode, CFG, llm=FakeLLM(), embedder=FakeEmbedder())
        assert err.value.reason


def _meme_llm():
    replies = iter(['{"questions": ["a?"]}', '{"done": true}', '{"answer": "Hale."}'])
    return FnLLM(lambda p, o: next(replies, "The cherry."))


def test_meme_and_compare(project, monkeypatch):
    monkeypatch.setattr(ask, "list_ollama_models", lambda: ["memo-memory:latest"])
    mem = FnLLM(lambda p, o: "from weights")
    result = ask.answer("q", "meme", CFG, llm=_meme_llm(), embedder=FakeEmbedder(), memory=mem)
    assert result["answer"] == "Hale." and result["mode"] == "meme"
    assert result["trace"][0]["reply"] == "from weights" and result["model_calls"] == 4
    both = ask.answer(
        "cherry?", "compare", CFG, llm=_meme_llm(), embedder=FakeEmbedder(), memory=mem
    )
    assert both["mode"] == "compare" and both["meme"]["answer"] == "Hale."
    assert both["rag"]["mode"] == "rag"
    assert both["model_calls"] == both["meme"]["model_calls"] + both["rag"]["model_calls"]


def test_available_modes(project):
    modes = ask.available_modes()
    assert modes["rag"] == {"enabled": True, "reason": ""}
    assert not modes["memory"]["enabled"] and "no trained Memory yet" in modes["memory"]["reason"]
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
        "memory_stale": True,  # run has no corpus_hash
    }


def test_memory_mode_enabled_when_installed(project, monkeypatch):
    monkeypatch.setattr(ask, "list_ollama_models", lambda: ["memo-memory:latest"])
    assert ask.available_modes(CFG)["memory"] == {"enabled": True, "reason": ""}
    assert ask.available_modes(CFG)["meme"]["enabled"]
    llm = FakeLLM()
    result = ask.answer("who?", "memory", CFG, llm=llm)
    assert result["answer"] == "The cherry." and result["mode"] == "memory"
    assert result["model_calls"] == 1 and result["trace"][0]["question"] == "who?"
    assert llm.messages[0] == {"role": "system", "content": CFG.memory.system_prompt}

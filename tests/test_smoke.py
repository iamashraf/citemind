"""One question through every available mode and the page build, with fakes and no browser."""

from citemind import ask, ui
from citemind.config import load_config
from fakes import FakeEmbedder, FakeLLM

CFG = load_config()


def test_every_available_mode_answers(project):
    modes = ask.available_modes()
    enabled = [m for m, info in modes.items() if info["enabled"]]
    assert enabled
    for mode in enabled:
        result = ask.answer("cherry?", mode, CFG, llm=FakeLLM(), embedder=FakeEmbedder())
        assert result["answer"] and result["mode"] == mode


def test_page_builds_with_every_mode_listed(project, monkeypatch):
    monkeypatch.setattr(ui.models, "list_ollama_models", lambda: ["a:1"])
    monkeypatch.setattr(ask, "list_ollama_models", lambda: [])
    assert ui.build_app(load_config()) is not None


def test_respond_reports_unavailable_mode(project):
    answer, trace, stats = ui._run("q", "memory", CFG)
    assert "no trained Memory yet" in answer and trace == [] and stats == ""


def _fake_answer(question, mode, cfg, **_):
    return {
        "answer": f"{mode} says hi",
        "trace": [{"mode": mode}],
        "model_calls": 2,
        "latency_ms": 7,
    }


def test_turn_single_mode_shows_answer_and_stats(monkeypatch):
    monkeypatch.setattr(ask, "answer", _fake_answer)
    text, trace = ui._turn("q", "rag", CFG)
    assert "rag says hi" in text and "2 model calls, 7 ms" in text and trace == [{"mode": "rag"}]


def test_turn_compare_labels_both_answers(monkeypatch):
    monkeypatch.setattr(ask, "answer", _fake_answer)
    text, trace = ui._turn("q", "compare", CFG)
    assert "**MeMo**\n\nmeme says hi" in text and "**RAG**\n\nrag says hi" in text
    assert set(trace) == {"MeMo", "RAG"}


def test_turn_reports_ollama_down(monkeypatch):
    def down(*a, **k):
        raise ui.httpx.ConnectError("refused")

    monkeypatch.setattr(ask, "answer", down)
    text, trace = ui._turn("q", "rag", CFG)
    assert "Cannot reach Ollama" in text and trace == []


def test_turn_reports_unavailable_mode(project):
    text, _ = ui._turn("q", "memory", CFG)
    assert "no trained Memory yet" in text

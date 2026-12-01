"""One question through every available mode and the page build, with fakes and no browser."""

from fakes import FakeEmbedder, FakeLLM
from memo import ask, ui
from memo.config import load_config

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

"""run_eval keeps the dense-only baseline unless --answerability asks for the gate."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from citemind.config import Answerability, load_config
from citemind.provider.answerability import BASE_MODEL

EVALS = Path(__file__).parents[2] / "evals"
sys.path[:0] = [str(EVALS)]

import run_eval  # noqa: E402


@pytest.fixture
def configured(monkeypatch):
    cfg = load_config(run_eval.DEFAULT_PATH)
    gate = Answerability("data/does-not-exist", -2.4, BASE_MODEL)
    provider = replace(cfg.provider, answerability=gate)
    monkeypatch.setattr(run_eval, "load_config", lambda path: replace(cfg, provider=provider))


def test_a_plain_run_strips_the_configured_gate(configured):
    server, p = run_eval.start(True)
    try:
        assert p.answerability is None and server.gate is None
    finally:
        server.shutdown()
        server.server_close()


def test_the_flag_loads_the_gate_and_a_broken_one_stops_the_run(configured):
    with pytest.raises(ValueError, match="build it first"):
        run_eval.start(True, answerability=True)


def test_the_flag_needs_a_configured_gate_and_the_real_embedder(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--answerability", "--fake"])
    with pytest.raises(SystemExit):
        run_eval.main()
    assert "--answerability needs provider.answerability" in capsys.readouterr().err


def test_in_a_gate_run_even_the_paraphrase_rows_are_in_sample_for_the_gate():
    row = {
        "id": "q",
        "kind": "near_miss",
        "source": "paraphrase",
        "gold_docs": [],
        "gold_spans": [],
    }
    got = run_eval.score(row, {"http": 200, "status": "none"}, 1.0)
    plain = run_eval.summarise([got])
    gated = run_eval.summarise([got], run_eval.GATE_SAMPLE)
    assert plain["near_miss/paraphrase"]["sample"] == "out-of-sample"
    assert "out-of-sample" not in str(gated)
    assert "in-sample for the gate (document level)" in run_eval.table(gated, gate=True)
    assert "in-sample for the gate" not in run_eval.table(plain)


def test_overlap_counts_eval_rows_that_nearly_repeat_a_generated_question():
    rows = [{"question": "What is the late payment fee?"}, {"question": "Can I fly to Mars?"}]
    made = [{"q": "What is the late payment fee on my card?"}, {"q": "Where is the cafe?"}]
    assert run_eval.overlap(rows, made) == {"eval_rows": 2, "near_duplicate": 1, "generated": 2}

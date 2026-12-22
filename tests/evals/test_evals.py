"""The eval harness: dataset shape, the fake-embedder run, and the promptfoo assertions."""

import json
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).parents[2] / "evals"
sys.path[:0] = [str(EVALS), str(EVALS / "promptfoo")]

import assertions  # noqa: E402
import build_dataset  # noqa: E402
import run_eval  # noqa: E402

HEAD = "---\naudience: public\napproved_by: x\neffective_date: 2026-01-01\n---\n"
DOC = HEAD + "# {t}\n\n## {t} rules\n\n{body}\n"


@pytest.fixture
def corpus(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "late-fees.md").write_text(
        DOC.format(t="Late fees", body="The late payment fee is 12 pounds.")
    )
    (folder / "loans.md").write_text(DOC.format(t="Loans", body="Loans are fixed for five years."))
    return folder


@pytest.fixture
def server(corpus):
    server, _ = run_eval.start(True, corpus=corpus)
    yield server
    server.shutdown()
    server.server_close()


def test_dataset_has_30_paraphrases_per_negative_kind_and_gold_for_answerable():
    rows = [
        json.loads(line) for line in (EVALS / "data" / "questions.jsonl").read_text().splitlines()
    ]
    para = [r for r in rows if r["source"] == "paraphrase"]
    assert sum(r["kind"] == "near_miss" for r in para) >= 30
    assert sum(r["kind"] == "out_of_scope" for r in para) >= 30
    assert all(r["gold_spans"] and r["gold_docs"] for r in rows if r["kind"] == "answerable")
    assert all(r["source"] in ("tune", "paraphrase") for r in rows)  # never the held-out set


def test_build_refuses_the_held_out_file():
    with pytest.raises(ValueError, match="heldout"):
        build_dataset.build(Path("corpus/synapse-docs"), Path("data/eval/answers_heldout.jsonl"))


def test_fake_run_scores_a_hit_and_a_miss(server):
    gold = {"id": "q1", "kind": "answerable", "source": "paraphrase", "gold_docs": ["late-fees"],
            "gold_spans": ["late-fees#s0"]}  # fmt: skip
    reply, ms = run_eval.ground(server.server_port, "late payment fee")
    s = run_eval.score(gold, reply, ms)
    assert s["found"] and s["recall3"] and s["doc1"]
    wrong = run_eval.score({**gold, "gold_spans": ["loans#s0"], "gold_docs": ["loans"]}, reply, ms)
    assert not wrong["recall3"] and not wrong["doc1"]


def test_summarise_groups_by_kind_and_source(server):
    rows = [
        {"id": "a", "kind": "answerable", "source": "tune", "gold_docs": ["loans"],
         "gold_spans": ["loans#s0"], "q": "loans fixed five years"},
        {"id": "b", "kind": "out_of_scope", "source": "paraphrase", "gold_docs": [],
         "gold_spans": [], "q": "zzz qqq"},
    ]  # fmt: skip
    scored = [run_eval.score(r, *run_eval.ground(server.server_port, r["q"])) for r in rows]
    groups = run_eval.summarise(scored)
    assert set(groups) == {
        "answerable",
        "answerable/tune",
        "out_of_scope",
        "out_of_scope/paraphrase",
    }
    assert groups["answerable"]["recall@3"] == 1.0
    assert "recall@3" not in groups["out_of_scope"]


def test_assertions_check_ids_confidence_and_hash(server):
    reply, _ = run_eval.ground(server.server_port, "late payment fee")
    out = json.dumps(reply)
    ctx = {"vars": {"gold_spans": json.dumps(["late-fees#s0"])}}
    assert assertions.answerable(out, ctx) is True
    assert (
        assertions.answerable(out, {"vars": {"gold_spans": json.dumps(["loans#s0"])}})["pass"]
        is False
    )
    assert assertions.evidence_hash(out, ctx) is True
    reply["evidence"][0]["sha256"] = "0" * 64
    assert assertions.evidence_hash(json.dumps(reply), ctx)["pass"] is False
    confident = {"status": "found", "evidence": [{"score": 0.9}]}
    assert assertions.declined(json.dumps(confident), ctx)["pass"] is False
    assert assertions.declined(json.dumps({**confident, "low_confidence": True}), ctx) is True
    assert assertions.declined(json.dumps({"status": "none", "evidence": []}), ctx) is True

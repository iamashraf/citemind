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
import tests as promptfoo_tests  # noqa: E402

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


def test_dataset_has_20_or_more_paraphrases_per_negative_kind_and_gold_for_answerable():
    rows = [
        json.loads(line) for line in (EVALS / "data" / "questions.jsonl").read_text().splitlines()
    ]
    para = [r for r in rows if r["source"] == "paraphrase"]
    # 8 paraphrase near-misses the corpus answers were relabelled answerable (evals/data/CHANGES.md)
    assert sum(r["kind"] == "near_miss" for r in para) >= 20
    assert sum(r["kind"] == "out_of_scope" for r in para) >= 30
    assert all(r["gold_spans"] and r["gold_docs"] for r in rows if r["kind"] == "answerable")
    for r in rows:  # gold_docs are the docs of the gold spans: recall and right_doc agree
        assert sorted({g.rsplit("#", 1)[0] for g in r["gold_spans"]}) == sorted(r["gold_docs"])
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
    assert assertions.answerable(out, ctx)["pass"] is True
    assert not assertions.answerable(out, {"vars": {"gold_spans": '["loans#s0"]'}})["pass"]
    assert assertions.evidence_hash(out, ctx) is True
    reply["evidence"][0]["sha256"] = "0" * 64
    assert assertions.evidence_hash(json.dumps(reply), ctx)["pass"] is False
    confident = {"status": "found", "evidence": [{"id": "citemind:x#s9", "score": 0.9}]}
    assert assertions.declined(json.dumps(confident), ctx)["pass"] is False
    low = assertions.declined(json.dumps({**confident, "low_confidence": True}), ctx)
    none = assertions.declined(json.dumps({"status": "none", "evidence": []}), ctx)
    assert low["pass"] and low["namedScores"] == {
        "none": 0,
        "low_confidence": 1,
        "confident_found": 0,
    }
    assert none["pass"] and none["namedScores"]["none"] == 1
    assert (
        assertions.answerable(
            json.dumps({**confident, "low_confidence": True}), {"vars": {"gold_spans": '["x#s0"]'}}
        )["namedScores"]["low_confidence"]
        == 1
    )


def test_no_evidence_returned_is_informational_and_summarised():
    one = {"status": "found", "evidence": [{"id": "citemind:x#s9", "score": 0.9}]}
    got = assertions.no_evidence_returned(json.dumps({"status": "none", "evidence": []}), {})
    assert got["pass"] and got["namedScores"] == {"no_evidence_returned": 1.0}
    got = assertions.no_evidence_returned(json.dumps({**one, "low_confidence": True}), {})
    assert got["pass"] and got["namedScores"] == {"no_evidence_returned": 0.0}
    tests = promptfoo_tests.generate_tests()
    neg = next(t for t in tests if t["description"].startswith("near_miss"))
    assert neg["assert"][-1]["weight"] == 0
    assert all(len(t["assert"]) == 2 for t in tests if t["description"].startswith("answerable"))
    rows = [
        {"kind": "near_miss", "outcome": o} for o in ("none", "low_confidence", "confident_found")
    ]
    line = run_eval.negatives_line([{"kind": "answerable", "outcome": "none"}, *rows])
    assert (
        "n=3" in line
        and "no_evidence_returned 1/3" in line
        and "low_confidence evidence returned 1/3" in line
    )
    assert "confident_found 1/3" in line


def test_a_low_confidence_reply_is_its_own_outcome_in_the_eval(server):
    row = {"id": "q", "kind": "near_miss", "source": "tune", "gold_docs": [], "gold_spans": []}
    reply = {"http": 200, "status": "found", "low_confidence": True,
             "evidence": [{"id": "citemind:loans#s0", "score": 0.1}]}  # fmt: skip
    got = run_eval.score(row, reply, 1.0)
    assert (got["outcome"], got["found"], got["low_confidence"]) == ("low_confidence", True, True)
    assert run_eval.score(row, {"http": 200, "status": "none"}, 1.0)["outcome"] == "none"
    groups = run_eval.summarise([got, {**got, "source": "paraphrase"}])
    assert groups["near_miss/tune"]["sample"] == "in-sample"
    assert groups["near_miss/paraphrase"]["sample"] == "out-of-sample"
    assert groups["near_miss"]["sample"] == "mixed"
    assert groups["near_miss"]["found"] == 1.0 and groups["near_miss"]["confident_found"] == 0.0

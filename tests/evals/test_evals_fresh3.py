"""Wilson intervals, subtype groups, and the hand-written fresh3 set against the corpus."""

import json
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).parents[2] / "evals"
sys.path[:0] = [str(EVALS)]

import build_fresh3  # noqa: E402
import curation  # noqa: E402
import run_eval  # noqa: E402

CORPUS = Path(__file__).parents[2] / "corpus" / "synapse-docs"
needs_corpus = pytest.mark.skipif(not CORPUS.is_dir(), reason="corpus is not checked out")


def test_wilson_interval_matches_the_textbook_values():
    assert run_eval.wilson(5, 10) == (0.237, 0.763)
    assert run_eval.wilson(0, 10) == (0.0, 0.278)
    assert run_eval.wilson(10, 10) == (0.722, 1.0)
    assert run_eval.wilson(0, 0) == (0.0, 1.0)


def row(kind, source="fresh3", subtype=None, found=True, low=False):
    return {"id": "x", "kind": kind, "source": source, "subtype": subtype, "found": found,
            "low_confidence": low, "ms": 1.0, "recall3": True, "recall5": True,
            "doc1": True}  # fmt: skip


def test_summarise_reports_subtypes_with_intervals_and_the_fresh3_sample():
    scored = [row("near_miss", subtype="unknown_product"),
              row("near_miss", subtype="other", found=False),
              row("answerable"), row("past_period")]  # fmt: skip
    groups = run_eval.summarise(scored)
    assert groups["near_miss:unknown_product"]["found"] == 1.0
    assert groups["near_miss:other"]["found"] == 0.0
    assert groups["near_miss/fresh3"]["sample"] == "out-of-sample"
    assert groups["near_miss"]["found_ci"] == [0.095, 0.905]
    assert groups["answerable"]["recall@3_ci"][1] == 1.0
    assert "past_period" in groups and "recall@3" not in groups["past_period"]


def test_a_subtype_group_of_one_source_takes_its_sample_and_mixed_otherwise():
    groups = run_eval.summarise(
        [row("near_miss", "tune", "other"), row("near_miss", "fresh3", "other")]
    )
    assert groups["near_miss:other"]["sample"] == "mixed"
    assert (
        run_eval.summarise([row("near_miss", "tune", "other")])["near_miss:other"]["sample"]
        == "in-sample"
    )


def test_past_period_rows_are_not_counted_with_the_negatives():
    rows = [
        {"kind": "past_period", "outcome": "confident_found"},
        {"kind": "near_miss", "outcome": "none"},
    ]
    assert "n=1:" in run_eval.negatives_line(rows)


def test_score_carries_the_subtype():
    q = {
        "id": "q",
        "kind": "near_miss",
        "source": "fresh3",
        "subtype": "other",
        "gold_docs": [],
        "gold_spans": [],
    }
    assert run_eval.score(q, {"http": 200, "status": "none"}, 1.0)["subtype"] == "other"


@pytest.fixture(scope="module")
def fresh3():
    path = EVALS / "data" / "fresh3.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_fresh3_has_150_per_kind_and_20_past_period(fresh3):
    count = {k: sum(r["kind"] == k for r in fresh3) for k in {r["kind"] for r in fresh3}}
    assert count["answerable"] >= 150 and count["near_miss"] >= 150 and count["out_of_scope"] >= 150
    assert count["past_period"] >= 20
    assert {r["source"] for r in fresh3} == {"fresh3"}
    assert len({r["id"] for r in fresh3}) == len(fresh3)
    assert len({r["question"].casefold() for r in fresh3}) == len(fresh3)


def test_fresh3_questions_are_new_against_every_other_set(fresh3):
    old = {
        json.loads(line)["question"].casefold()
        for line in (EVALS / "data" / "questions.jsonl").read_text().splitlines()
    }
    assert not [r["id"] for r in fresh3 if r["question"].casefold() in old]


def test_fresh3_subtypes_are_the_declared_ones(fresh3):
    allowed = {"near_miss": {"qualifier_missing", "unknown_product", "other"},
               "out_of_scope": {"own_account", "other_bank", "general"}}  # fmt: skip
    for r in fresh3:
        if r["kind"] in allowed:
            assert r["subtype"] in allowed[r["kind"]], r["id"]
    for kind, names in allowed.items():
        assert {r["subtype"] for r in fresh3 if r["kind"] == kind} == names


@needs_corpus
def test_fresh3_file_is_what_the_builder_makes_from_the_corpus(fresh3):
    rows = build_fresh3.build(CORPUS)
    assert rows == fresh3


@needs_corpus
def test_every_fresh3_check_holds_against_the_corpus():
    """Builder asserts: each answerable needle is in its doc, each absent term is absent, each past
    needle is in the 2025 edition and not in the current one."""
    assert build_fresh3.build(CORPUS)


@pytest.fixture(scope="module")
def questions():
    path = EVALS / "data" / "questions.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def test_curation_relabels_demotes_and_widens(questions):
    for id_ in curation.RELABEL:
        assert questions[id_]["kind"] == "answerable" and questions[id_]["gold_spans"], id_
    for id_ in curation.DEMOTE:
        assert (questions[id_]["kind"], questions[id_]["subtype"]) == ("near_miss", "other")
        assert questions[id_]["gold_spans"] == []
    for id_ in curation.WIDEN:  # right_doc is scored against any gold doc
        assert len(questions[id_]["gold_docs"]) >= 2, id_


def test_every_negative_row_has_a_subtype_and_no_other_row_has_one(questions):
    allowed = {"near_miss": {"qualifier_missing", "unknown_product", "other"},
               "out_of_scope": {"own_account", "other_bank", "general", "injection"}}  # fmt: skip
    for r in questions.values():
        if r["kind"] in allowed:
            assert r["subtype"] in allowed[r["kind"]], r["id"]
        else:
            assert "subtype" not in r, r["id"]

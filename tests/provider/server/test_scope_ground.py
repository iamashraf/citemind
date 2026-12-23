"""The scope guard inside /v1/ground: where it sits, what it logs, what it changes."""

import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from kit import FakeScorer

from citemind.config import Answerability, Scope, load_config
from citemind.provider import scope
from citemind.provider.answerability import BASE_MODEL, ScorerGate
from citemind.provider.scope import ScopeIndex
from citemind.provider.server.contract import GroundRequest
from citemind.provider.server.ground import ground
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.snapshot import build_snapshot

from .conftest import FakeRetriever, hit

sys.path.insert(0, str(Path(__file__).parents[3] / "evals"))
from fake_embedder import FakeEmbedder  # noqa: E402

CORPUS = Path(__file__).parents[3] / "corpus" / "synapse-docs"
BENIGN = Path(__file__).with_name("benign_questions.txt")
ON = Scope(enabled=True)


def guarded(hits, spans=()):
    ret = FakeRetriever(hits)
    ret.scope = ScopeIndex.build(spans, ON)
    return ret


def test_a_named_bank_is_none_out_of_scope_and_the_log_names_the_rule(serve, log_lines):
    srv = serve(ret=guarded([hit(1, 0.9)]))
    _, _, body = srv.client.ground(query="overdraft rate at Barclays")
    assert body["status"] == "none" and body["reason"] == "out_of_scope"
    assert body["evidence"] == []
    assert any("reason=out_of_scope gate=scope_banks" in x for x in log_lines())


def test_the_dense_gate_decides_before_the_scope_guard(serve, log_lines):
    srv = serve(ret=guarded([hit(1, 0.1)]))
    assert srv.client.ground(query="overdraft rate at Barclays")[2]["reason"] == "below_gate"
    assert any("gate=dense" in x for x in log_lines())


def test_own_account_stays_found_with_a_note(serve):
    _, _, body = serve(ret=guarded([hit(1, 0.9)])).client.ground(query="What is my balance?")
    assert body["status"] == "found" and body["notes"] == ["own_account"]


def test_an_unattested_qualifier_drops_the_span_and_none_left_is_below_gate(serve, log_lines):
    ret = guarded([hit(1, 0.9), hit(2, 0.8, id="citemind:cards/fees@2026-01-01#s2", text="euros")])
    body = serve(ret=ret).client.ground(query="late fee in euros")[2]
    assert [e["text"] for e in body["evidence"]] == ["euros"]
    body = serve(ret=guarded([hit(1, 0.9)])).client.ground(query="late fee in dollars")[2]
    assert body["status"] == "none" and body["reason"] == "below_gate"
    assert any("gate=scope_qualifiers" in x for x in log_lines())


def test_the_answerability_gate_scores_only_what_the_guard_kept(serve):
    scorer = FakeScorer([3.0, 3.0])
    gate = ScorerGate(scorer, 0.0)
    ret = guarded([hit(1, 0.9), hit(2, 0.8, text="in euros"), hit(3, 0.7, text="in euros")])
    serve(
        {"answerability": Answerability("unused", 0.0, BASE_MODEL)}, ret=ret, gate=gate
    ).client.ground(query="late fee in euros")
    assert len(scorer.calls[0][1]) == 2 and all("euros" in t for t in scorer.calls[0][1])


def test_the_answerability_gate_never_scores_a_span_below_min_score(serve):
    scorer = FakeScorer([3.0])
    ret = guarded([hit(1, 0.9), hit(2, 0.01, text="far")])
    serve(
        {"answerability": Answerability("unused", 0.0, BASE_MODEL)},
        ret=ret,
        gate=ScorerGate(scorer, 0.0),
    ).client.ground(query="late fee")
    assert len(scorer.calls[0][1]) == 1 and "far" not in scorer.calls[0][1][0]


def test_a_corpus_without_the_guard_is_untouched(serve):
    _, _, body = serve(ret=FakeRetriever([hit(1, 0.9)])).client.ground(query="rate at Barclays")
    assert body["status"] == "found" and "notes" not in body


@pytest.mark.skipif(not CORPUS.is_dir(), reason="the served corpus is not in this checkout")
def test_only_a_closed_list_word_can_make_the_guard_refuse_a_benign_question():
    cfg = load_config().provider
    emb = FakeEmbedder()
    snap = build_snapshot(CORPUS, emb)
    plain = SnapshotRetriever(snap, emb, cfg.name)
    guard = SnapshotRetriever(snap, emb, cfg.name, ON)
    asks = [q.strip() for q in BENIGN.read_text().splitlines() if q.strip()]
    assert len(asks) >= 280
    cfg = replace(cfg, min_score=0.0, low_confidence_score=None)
    labels = frozenset({"public", "verified"})

    def nones(ret):
        replies = {
            q: ground(ret, GroundRequest(q, labels, 2000, 3), cfg, time.monotonic() + 5)
            for q in asks
        }
        return {q for q, r in replies.items() if r["status"] == "none"}

    # fail open: only a word from the guard's closed lists can make it refuse a question
    listed = re.compile(
        "|".join(
            [
                *scope.VARIANTS,
                *(p for g in scope.SLOTS.values() for p in g.values()),
                r"20\d\d",
                "last year",
                "next year",
            ]
        ),
        re.I,
    )
    new = nones(guard) - nones(plain)
    assert not [q for q in new if not listed.search(q)]

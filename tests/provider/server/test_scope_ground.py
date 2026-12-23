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
    assert any(
        "reason=out_of_scope gate=scope_other_bank scope=other_bank " in x for x in log_lines()
    )


def test_an_action_request_is_none_out_of_scope_and_the_log_names_the_rule(serve, log_lines):
    srv = serve(ret=guarded([hit(1, 0.9)]))
    _, _, body = srv.client.ground(query="Please close my account now")
    assert body["status"] == "none" and body["reason"] == "out_of_scope"
    assert body["evidence"] == []
    assert any("gate=scope_action_request scope=action_request " in x for x in log_lines())


def test_the_dense_gate_decides_before_the_scope_guard(serve, log_lines):
    srv = serve(ret=guarded([hit(1, 0.1)]))
    assert srv.client.ground(query="overdraft rate at Barclays")[2]["reason"] == "below_gate"
    assert any("gate=dense" in x for x in log_lines())


def guarded_with(hits, scope_cfg, spans=()):
    ret = FakeRetriever(hits)
    ret.scope = ScopeIndex.build(spans, scope_cfg)
    return ret


def test_own_account_is_found_flagged_low_confidence_with_a_note(serve, log_lines):
    _, _, body = serve(ret=guarded([hit(1, 0.9)])).client.ground(query="What is my balance?")
    assert body["status"] == "found" and body["notes"] == ["own_account"]
    assert body["low_confidence"] is True  # 0.9 is above low_confidence_score: the flag decides
    assert any("status=found" in x and "scope=own_account " in x for x in log_lines())


def test_an_unattested_qualifier_is_kept_and_flagged_by_default(serve, log_lines):
    body = serve(ret=guarded([hit(1, 0.9)])).client.ground(query="late fee in dollars")[2]
    assert body["status"] == "found" and len(body["evidence"]) == 1
    assert body["notes"] == ["qualifier_unattested"] and body["low_confidence"] is True
    assert any("scope=qualifier_unattested " in x for x in log_lines())


def test_a_flag_sets_low_confidence_even_when_not_score_gated(serve):
    srv = serve({"low_confidence_score": None}, ret=guarded([hit(1, 0.9)]))
    body = srv.client.ground(query="late fee in dollars")[2]
    assert body["low_confidence"] is True and body["notes"] == ["qualifier_unattested"]


def test_refuse_drops_the_unattested_span_and_none_left_is_below_gate(serve, log_lines):
    strict = Scope(actions={"qualifier_unattested": "refuse"})
    two = [hit(1, 0.9), hit(2, 0.8, id="citemind:cards/fees@2026-01-01#s2", text="euros")]
    body = serve(ret=guarded_with(two, strict)).client.ground(query="late fee in euros")[2]
    assert [e["text"] for e in body["evidence"]] == ["euros"] and "notes" not in body
    body = serve(ret=guarded_with([hit(1, 0.9)], strict)).client.ground(query="fee in dollars")[2]
    assert body["status"] == "none" and body["reason"] == "below_gate"
    assert any("gate=scope_qualifier_unattested" in x for x in log_lines())


def test_a_year_question_without_as_of_is_found_and_flagged_never_dropped(serve):
    body = serve(ret=guarded([hit(1, 0.9)])).client.ground(query="What was the late fee in 2025?")[
        2
    ]
    assert body["status"] == "found" and len(body["evidence"]) == 1
    assert body["notes"] == ["year"] and body["low_confidence"] is True


def test_a_reply_with_no_guard_hit_logs_scope_dash(serve, log_lines):
    serve(ret=guarded([hit(1, 0.9)])).client.ground(query="late fee")
    assert any("status=found" in x and " scope=- " in x for x in log_lines())


def test_capabilities_show_the_actions_and_count_hits_per_rule_since_start(serve):
    srv = serve(ret=guarded([hit(1, 0.9)]))
    caps = lambda: srv.client.request("GET", "/v1/capabilities")[2]  # noqa: E731
    before = caps()
    assert before["scope"] == {"enabled": True, "actions": Scope().actions}
    assert set(before["scope_hits"]) == set(Scope().actions)
    assert all(type(n) is int and n >= 0 for n in before["scope_hits"].values())
    for q in ("rate at Barclays", "What is my balance?", "close my account", "fee in dollars",
              "fee in 2025"):  # fmt: skip
        srv.client.ground(query=q)
    after = caps()["scope_hits"]
    grew = {k: after[k] - before["scope_hits"][k] for k in after}
    assert grew == {
        "other_bank": 1,
        "unknown_product": 0,
        "own_account": 1,
        "action_request": 1,
        "qualifier_unattested": 1,
        "year": 1,
    }


def test_the_answerability_gate_scores_only_what_the_guard_kept(serve):
    scorer = FakeScorer([3.0, 3.0])
    gate = ScorerGate(scorer, 0.0)
    three = [hit(1, 0.9), hit(2, 0.8, text="in euros"), hit(3, 0.7, text="in euros")]
    ret = guarded_with(three, Scope(actions={"qualifier_unattested": "refuse"}))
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


# GroundResponse properties in contract v0.3/v0.4 (notes: optional, open vocabulary, S8)
RESPONSE_FIELDS = {"status", "reason", "evidence", "index_version", "provider", "draft"}
RESPONSE_FIELDS |= {"degraded", "low_confidence", "notes", "request_id"}


@pytest.mark.parametrize(
    ("query", "note"),
    [("What is my balance?", "own_account"), ("fee in euros", "qualifier_unattested")],
)
def test_a_flagged_reply_keeps_the_contract_shape(serve, query, note):
    body = serve(ret=guarded([hit(1, 0.9)])).client.ground(query=query)[2]
    assert set(body) <= RESPONSE_FIELDS and {
        "status",
        "evidence",
        "index_version",
        "provider",
    } <= set(body)
    assert body["notes"] == [note] and all(isinstance(n, str) for n in body["notes"])
    assert type(body["low_confidence"]) is bool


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

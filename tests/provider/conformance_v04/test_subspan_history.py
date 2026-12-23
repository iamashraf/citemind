"""Retained editions and sub-span vectors together: history keeps its vectors, views gate them."""

import time

from kit import rejected

from citemind.config import Scope
from citemind.provider.server.contract import GroundRequest
from citemind.provider.server.ground import ground
from citemind.provider.server.retriever import SnapshotRetriever

from .bank import ALL, CFG, B, Bank, body

OLD = "# Card fees\n\nIntro words.\n\nThe zebra surcharge is twelve. We are not Barclays.\n"
HIT = "Card fees > Card fees\nThe zebra surcharge is twelve. We are not Barclays."  # a's sub-span


def _history(bank):
    bank.put("a", OLD, "2025-01-01")
    bank.retain("b", B, "2026-01-01", ["a"])
    return bank.store.snapshot


def test_a_retained_edition_keeps_its_sub_spans_and_only_a_past_view_ranks_them(bank, embedder):
    snap = _history(bank)
    a = [i for i, s in enumerate(snap.spans) if s.doc_id == "a"]
    assert a and set(a) <= set(snap.sub_owner.tolist())  # a's sub-span rows survived the retain
    query = embedder.embed([HIT])[0]
    assert {s.doc_id for s, _ in snap.search(query, frozenset(ALL), 5)} == {"b"}
    for view in ({"include_superseded": True}, {"as_of": "2025-06-01"}):
        (top, score), *_ = snap.search(query, frozenset(ALL), 5, **view)
        assert top.doc_id == "a" and score > 0.999  # scored by its sub-span


def test_ground_default_never_returns_a_superseded_edition_whose_sub_span_scores_best(bank):
    _history(bank)
    assert bank.docs(query=HIT) == ["b"]
    assert bank.ask(query=HIT, include_superseded=True)[0]["document_id"] == "a"


def test_a_restart_keeps_the_history_and_every_vector(make_store, embedder):
    bank = Bank(make_store(), embedder)
    snap = _history(bank)
    bank.store.close()
    again = make_store().snapshot
    assert again.index_version == snap.index_version
    assert again.vector_count() == snap.vector_count() and len(again.sub_vectors) > 0
    assert [(s.doc_id, s.superseded_by, s.valid_until) for s in again.spans] == [
        (s.doc_id, s.superseded_by, s.valid_until) for s in snap.spans
    ]


def test_retained_history_counts_against_max_total_vectors(make_store, embedder):
    text = "# Doc\n\nIntro.\n\nMore intro.\n"  # 1 span, 3 vectors
    bank = Bank(make_store(max_total_vectors=5), embedder)
    bank.put("a", text, "2025-01-01")
    keep = body(
        text.replace("Intro", "Start"), "2026-01-01", supersedes=["a"], keep_superseded=True
    )
    assert rejected(lambda: bank.store.put("b", keep)) == (413, "too_many_spans", "total")
    erase = body(text.replace("Intro", "Start"), "2026-01-01", supersedes=["a"])
    assert bank.store.put("b", erase)[1] == "applied"  # a v0.3 supersede frees a's vectors


def test_the_scope_guard_reads_old_editions_only_for_a_past_request(bank, embedder):
    retriever = SnapshotRetriever(_history(bank), embedder, "citemind", Scope(enabled=True))

    def reply(**view):
        request = GroundRequest("late fee at Barclays", frozenset(ALL), 2000, 5, **view)
        return ground(retriever, request, CFG, time.monotonic() + 5)

    assert reply()["reason"] == "out_of_scope"  # only the superseded edition names Barclays
    assert reply(include_superseded=True)["status"] == "found"

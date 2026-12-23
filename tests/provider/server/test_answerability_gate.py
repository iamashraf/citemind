"""The optional answerability gate in /v1/ground: keeps, drops, deadline, fail closed."""

import time

import pytest
from kit import FakeScorer

from citemind.config import Answerability
from citemind.provider.answerability import BASE_MODEL, ScorerGate, pair_text

from .conftest import FakeRetriever, hit

CONFIGURED = {"answerability": Answerability("unused", 0.0, BASE_MODEL)}
HITS = [hit(1, 0.9), hit(2, 0.8), hit(3, 0.7)]


def served(serve, scorer, min_logit=0.0, ret=None, **limits):
    gate = ScorerGate(scorer, min_logit)
    return serve(CONFIGURED, ret or FakeRetriever(HITS), gate=gate, **limits).client


def test_a_found_reply_that_passes_the_gate_is_the_ungated_reply(serve):
    plain = serve(ret=FakeRetriever(HITS)).client.ground()[2]
    gated = served(serve, FakeScorer([3.0, -3.0])).ground()[2]
    plain.pop("request_id"), gated.pop("request_id")
    assert gated == plain and gated["status"] == "found"
    assert set(gated) == {"status", "evidence", "index_version", "provider", "low_confidence"}


def test_a_question_the_scorer_rejects_is_none_below_gate(serve):
    scorer = FakeScorer([-4.0, -1.0])
    _, _, body = served(serve, scorer, min_logit=0.0).ground()
    assert body["status"] == "none" and body["reason"] == "below_gate" and body["evidence"] == []
    assert len(scorer.calls) == 1


def test_the_log_says_which_gate_refused(serve, log_lines):
    served(serve, FakeScorer([-4.0, -4.0])).ground()  # dense passes, the scorer says no
    served(serve, FakeScorer(), ret=FakeRetriever([hit(1, 0.1)])).ground()  # under min_score
    refusals = [x for x in log_lines() if "reason=below_gate" in x]
    assert [x.split()[3] for x in refusals] == ["gate=answerability", "gate=dense"]


LOGITS = [([-1.0, 2.0], True), ([2.0, -9.0], True), ([1.99, 1.5], False), ([-9.0, -9.0], False)]


@pytest.mark.parametrize(("logits", "passes"), LOGITS)
def test_the_best_of_the_top_two_must_reach_min_logit(serve, logits, passes):
    body = served(serve, FakeScorer(logits), min_logit=2.0).ground()[2]
    assert (body["status"] == "found") is passes


def test_the_scorer_sees_the_top_two_pairs_in_training_format(serve):
    scorer = FakeScorer()
    served(serve, scorer).ground(query="late fee")
    want = [pair_text(h.title, h.heading_path, h.text) for h in HITS[:2]]
    assert scorer.calls == [("late fee", want)]
    assert want[0].startswith("Card fees > Late\nThe  late fee")  # last heading, verbatim body


def test_one_requested_item_still_scores_two_spans_and_returns_one(serve):
    ret = FakeRetriever(HITS)
    scorer = FakeScorer()
    body = served(serve, scorer, ret=ret).ground(max_items=1)[2]
    assert ret.calls[0][2] == 2 and len(scorer.calls[0][1]) == 2
    assert len(body["evidence"]) == 1


def test_without_a_gate_the_retriever_gets_max_items_and_nothing_is_scored(serve):
    ret = FakeRetriever(HITS)
    serve(ret=ret).client.ground(max_items=1)
    assert ret.calls[0][2] == 1


def test_hits_under_min_score_never_reach_the_scorer(serve):
    scorer = FakeScorer()
    ret = FakeRetriever([hit(1, 0.1), hit(2, 0.05)])
    body = served(serve, scorer, ret=ret).ground()[2]
    assert body["reason"] == "below_gate" and scorer.calls == []


def test_a_slow_scorer_ends_at_the_deadline_as_none(serve):
    client = served(serve, FakeScorer(delay=1.0))
    start = time.monotonic()
    _, _, body = client.ground(deadline_ms=150)
    assert body["status"] == "none" and body["reason"] == "deadline"
    assert time.monotonic() - start < 0.8


def test_a_late_scorer_is_none_even_when_it_returned(serve):
    client = served(serve, FakeScorer(delay=0.25))
    _, _, body = client.ground(deadline_ms=200)
    assert body["reason"] == "deadline"


@pytest.mark.parametrize(
    "scorer",
    [
        FakeScorer(error=RuntimeError("boom")),
        FakeScorer([float("nan"), 9.0]),  # nan < x is False: it would pass if not checked
        FakeScorer([float("inf"), 9.0]),
        FakeScorer([9.0]),  # one score for two spans
    ],
)
def test_a_scorer_failure_is_503_never_found(serve, scorer):
    status, _, body = served(serve, scorer).ground()
    assert status == 503 and body["error"] == "unavailable" and "evidence" not in body


def test_capabilities_do_not_show_the_gate(serve):
    off = serve().client.request("GET", "/v1/capabilities")[2]
    on = served(serve, FakeScorer()).request("GET", "/v1/capabilities")[2]
    assert on == off and "answerab" not in str(on).lower()


def test_the_log_line_keeps_its_shape(serve, log_lines):
    served(serve, FakeScorer([-9.0, -9.0])).ground()
    line = "ground status=none reason=below_gate gate=answerability scope=- low=False ids=-"
    assert line in log_lines()  # the reply stays below_gate; only the log names the gate


def test_config_and_gate_go_together(serve):
    with pytest.raises(ValueError, match="go together"):
        serve(CONFIGURED)
    with pytest.raises(ValueError, match="go together"):
        serve(gate=ScorerGate(FakeScorer(), 0.0))

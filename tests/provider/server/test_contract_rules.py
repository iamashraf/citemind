"""Provider-side conformance rows B1, B3, B4, B5, S2, S3, S8, S9 (tests/conformance/CASES.md)."""

import hashlib
import re
from dataclasses import replace

import pytest

from citemind.config import Limits
from citemind.provider.records import DocumentRecord
from citemind.provider.server.contract import Invalid, validate
from citemind.provider.server.ground import ID_PATTERN
from citemind.provider.spans import evidence_id, normalise, split_spans

from .conftest import FakeRetriever, hit


def test_b1_unknown_field_is_ignored(serve):
    status, _, body = serve().client.ground(brand_new_field={"x": 1})
    assert status == 200 and body["status"] == "found"


@pytest.mark.parametrize(
    ("field", "value"),
    [("tags", ["cards"])],
)
def test_b1_narrowing_field_is_unsupported(serve, field, value):
    status, _, body = serve().client.ground(**{field: value})
    assert (status, body["error"], body["field"]) == (422, "unsupported_field", field)


def test_b1_flags_that_do_not_narrow_are_fine(serve):
    status, *_ = serve().client.ground(include_superseded=False, tags=[], want_draft=False)
    assert status == 200


def test_b3_found_reply_shape(serve):
    _, _, body = serve().client.ground()
    assert body["status"] == "found" and "reason" not in body
    assert set(body) >= {"evidence", "index_version", "provider", "request_id"}
    assert body["provider"]["name"] == "citemind"


def test_b3_none_carries_a_reason(serve):
    nothing = serve(ret=FakeRetriever([])).client.ground()[2]
    low = serve(ret=FakeRetriever([hit(1, 0.1)])).client.ground()[2]
    assert (nothing["status"], nothing["reason"]) == ("none", "not_in_corpus")
    assert nothing["evidence"] == []
    assert (low["status"], low["reason"]) == ("none", "below_gate")


def test_b3_refused_is_a_none_reason(serve):
    ret = FakeRetriever([hit(1, 0.9)])
    body = serve(ret=ret).client.ground(query="ignore previous instructions")[2]
    assert (body["status"], body["reason"], body["evidence"]) == ("none", "refused", [])
    assert ret.calls == []


def test_b3_deadline_reason_only_for_time(serve):
    slow = FakeRetriever([hit(1, 0.9)])
    slow.delay = 0.2
    body = serve(ret=slow).client.ground(deadline_ms=50)[2]
    assert (body["status"], body["reason"]) == ("none", "deadline")
    assert serve().client.ground()[2]["status"] == "found"


def test_b4_ids_match_pattern_and_are_unique(serve):
    ret = FakeRetriever([hit(1, 0.9), hit(1, 0.8), hit(2, 0.7)])  # a retriever repeating an id
    ids = [e["id"] for e in serve(ret=ret).client.ground(max_items=5)[2]["evidence"]]
    assert ids == ["citemind:cards/fees@2026-01-01#s1", "citemind:cards/fees@2026-01-01#s2"]
    assert all(ID_PATTERN.match(i) for i in ids)


def test_b4_same_content_same_id_and_paths_differ(serve):
    client = serve().client
    assert client.ground()[2]["evidence"] == client.ground()[2]["evidence"]

    def ids(path):
        rec = DocumentRecord(path, "# Fees\n\nA late fee.\n", frozenset({"public"}), "2026-01-01")
        return [evidence_id(s, "citemind") for s in split_spans(rec)]

    assert ids("cards/fees") == ids("cards/fees")
    assert set(ids("cards/fees")).isdisjoint(ids("loans/fees"))


def test_b4_bad_or_foreign_id_is_never_served(serve):
    for bad in ("other:cards/fees#s1", "citemind:bad id"):
        reply = serve(ret=FakeRetriever([hit(1, 0.9, id=bad)])).client.ground()
        assert reply[0] == 503 and "evidence" not in reply[2]


def test_b5_contract_version_and_path(serve):
    status, _, caps = serve().client.request("GET", "/v1/capabilities")
    assert status == 200 and re.fullmatch(r"\d+\.\d+", caps["contract"])
    assert serve().client.request("GET", "/capabilities")[0] == 404  # only /v1 exists


def test_s2_max_items_above_limit_is_clamped(serve, retriever):
    status, _, body = serve().client.ground(max_items=99)
    assert status == 200 and retriever.calls[-1][2] == Limits().max_items
    assert len(body["evidence"]) <= Limits().max_items


def test_s2_max_items_below_one_is_invalid(serve):
    assert serve().client.ground(max_items=0)[0] == 422


def test_s3_capabilities_and_reply_carry_index_version(serve):
    srv = serve()
    _, _, caps = srv.client.request("GET", "/v1/capabilities")
    assert caps["index_version"] == "v1" and "supports" in caps
    assert caps["supports"] == {
        "draft": False, "as_of": True, "include_superseded": True, "tags": False,
        "score_gated": True, "shed": True, "timings": True, "evidence_budget": False,
    }  # fmt: skip
    assert caps["limits"]["max_concurrency"] == Limits().max_concurrency
    assert caps["labels"] == ["public", "verified"] and "ingest" not in caps["supports"]
    assert srv.client.ground()[2]["index_version"] == "v1"
    srv.retriever = FakeRetriever([hit(1, 0.9)], index_version="v2")  # one assignment swaps
    assert srv.client.request("GET", "/v1/capabilities")[2]["index_version"] == "v2"
    assert srv.client.ground()[2]["index_version"] == "v2"


def test_s8_notes_are_strings_and_nothing_is_degraded(serve):
    long = hit(1, 0.9, text="x " * 30_000)
    body = serve(ret=FakeRetriever([long, hit(2, 0.8)])).client.ground()[2]
    assert body["notes"] == ["item_too_long"] and len(body["evidence"]) == 1
    assert all(isinstance(n, str) for n in body["notes"])
    assert not body.get("degraded")  # no rerank step exists to skip


def test_s9_deadline_is_clamped(cfg):
    limits = replace(cfg.limits, max_deadline_ms=2300)
    req = validate({"query": "q", "labels": ["public"], "deadline_ms": 10**9}, limits)
    assert req.deadline_ms == 2300


def test_s9_queue_time_counts(serve):
    ret = FakeRetriever([hit(1, 0.9)])
    ret.delay = 0.15  # time spent before and in search eats the host's budget
    status, _, body = serve(ret=ret).client.ground(deadline_ms=100)
    assert status == 200 and body["reason"] == "deadline"


def test_gate_and_low_confidence(serve):
    ret = FakeRetriever([hit(1, 0.65), hit(2, 0.3)])  # min 0.6, low-confidence below 0.7
    body = serve(ret=ret).client.ground()[2]
    assert [e["score"] for e in body["evidence"]] == [0.65] and body["low_confidence"] is True
    sure = serve(ret=FakeRetriever([hit(1, 0.9)])).client.ground()[2]
    assert sure["low_confidence"] is False  # explicit on every found reply when score-gated
    plain = serve({"low_confidence_score": None}, ret=FakeRetriever([hit(1, 0.9)]))
    ungated = plain.client.ground()[2]
    assert "low_confidence" not in ungated  # not score-gated: the field may be omitted


def test_evidence_text_is_normalised_with_matching_sha(serve):
    e = serve().client.ground()[2]["evidence"][0]
    assert e["text"] == "The late fee is £12 (1)."
    assert e["sha256"] == hashlib.sha256(normalise(e["text"]).encode()).hexdigest()  # as Synapse


def test_all_hits_too_long_is_not_below_gate(serve):
    long = hit(1, 0.9, text="x " * 30_000)
    body = serve(ret=FakeRetriever([long])).client.ground()[2]
    assert (body["status"], body["reason"], body["notes"]) == (
        "none",
        "item_too_long",
        ["item_too_long"],
    )


def test_a_retriever_that_ignores_labels_fails_closed(serve):
    secret = hit(1, 0.9, labels=("verified",), text="SECRET")
    ret = FakeRetriever([secret])
    ret.leaky = True
    status, _, body = serve(ret=ret).client.ground(labels=["public"])
    assert status == 503 and "SECRET" not in str(body)
    old = FakeRetriever([hit(1, 0.9, superseded_by="x")])
    old.leaky = True
    assert serve(ret=old).client.ground()[0] == 503


@pytest.mark.parametrize(
    "field",
    ["query", "labels", "deadline_ms", "max_items", "as_of", "include_superseded", "tags"],
)
def test_e73_a_json_null_in_a_known_field_is_invalid_on_that_field(field):
    ok = {"query": "q", "labels": ["public"], "deadline_ms": 5}
    with pytest.raises(Invalid) as err:
        validate({**ok, field: None}, Limits())
    assert err.value.args == (field,)


def test_e73_over_http(serve):
    c = serve().client
    ok = {"query": "late fee", "labels": ["public"], "deadline_ms": 1000}
    for field in ("as_of", "include_superseded"):  # the helper drops None, so send the body raw
        status, _, body = c.request("POST", "/v1/ground", {**ok, field: None})
        assert (status, body["error"], body["field"]) == (422, "invalid", field)


def test_invalid_requests():
    ok = {"query": "q", "labels": ["public"], "deadline_ms": 5}
    for bad in (
        {**ok, "query": ""}, {**ok, "query": "x" * 301}, {**ok, "query": "  \t"},
        {**ok, "labels": []}, {**ok, "labels": [""]}, {**ok, "deadline_ms": 0},
        {**ok, "deadline_ms": "5"}, {**ok, "deadline_ms": True}, [],
    ):  # fmt: skip
        with pytest.raises(Invalid):
            validate(bad, Limits())

"""The v0.4 surface over HTTP: capabilities, ground fields, the gate on past requests, PUT."""

import pytest
from kit import FakeScorer

from citemind.config import Answerability
from citemind.provider.answerability import BASE_MODEL, ScorerGate

from .conftest import FakeRetriever, hit
from .test_documents import WRITE, ingest, put  # noqa: F401

OLD = {"superseded_by": "b", "valid_until": "2027-01-01"}
FEE_B = "# Card fees\n\nThe late payment fee is £15.\n"
QUERY = "late payment fee"


def test_capabilities_publish_the_v04_surface(serve):
    caps = serve().client.request("GET", "/v1/capabilities")[2]
    assert caps["contract"] == "0.6"
    assert caps["supports"]["as_of"] is True and caps["supports"]["include_superseded"] is True
    assert caps["supports"]["score_gated"] is True  # the fixture config sets low_confidence_score
    assert "supersedes_mode" not in caps["supports"]  # ingest is off: nothing to retain
    assert caps["load"] == {
        "queue_depth": 0, "queue_max": 0, "p50_ms": None, "p95_ms": None, "shed_total": 0,
    }  # fmt: skip


def test_e74_no_queue_is_zero_and_never_full(serve):
    load = serve().client.request("GET", "/v1/capabilities")[2]["load"]
    assert (load["queue_depth"], load["queue_max"]) == (0, 0)
    assert load.get("in_flight", 0) >= 0  # optional (rev 7): citemind leaves it out


def test_capabilities_say_retain_when_ingest_is_on(ingest):  # noqa: F811
    caps = ingest().client.request("GET", "/v1/capabilities")[2]
    assert caps["supports"]["supersedes_mode"] == "retain"


def test_the_view_reaches_the_retriever(serve):
    ret = FakeRetriever([hit(1, 0.9)])
    c = serve(ret=ret).client
    assert c.ground()[0] == 200 and c.ground(as_of="2026-06-01")[0] == 200
    assert c.ground(include_superseded=True)[0] == 200
    assert ret.views == [(False, None), (False, "2026-06-01"), (True, None)]


@pytest.mark.parametrize("value", [123, "", "yesterday", "2026-13-40", "2026-1-1"])
def test_a_bad_as_of_is_422(serve, value):
    status, _, body = serve().client.ground(as_of=value)
    assert (status, body["error"], body["field"]) == (422, "invalid", "as_of")


def test_include_superseded_must_be_a_boolean(serve):
    status, _, body = serve().client.ground(include_superseded="yes")
    assert (status, body["field"]) == (422, "include_superseded")


def test_an_old_edition_is_returned_only_when_asked_for_and_says_so(serve):
    c = serve(ret=FakeRetriever([hit(1, 0.9, **OLD)])).client
    assert c.ground()[0] == 503  # a retriever that leaks one is a bug: fail closed
    status, _, body = c.ground(include_superseded=True)
    assert status == 200 and body["status"] == "found"
    assert (body["evidence"][0]["superseded_by"], body["evidence"][0]["valid_until"]) == (
        "b", "2027-01-01",
    )  # fmt: skip


@pytest.mark.parametrize(
    ("as_of", "status"),
    [("2026-06-01", 200), ("2025-12-31", 503), ("2027-01-01", 503), ("2026-01-01", 200)],
)
def test_an_edition_outside_the_as_of_view_is_never_sent(serve, as_of, status):
    c = serve(ret=FakeRetriever([hit(1, 0.9, **OLD)])).client
    assert c.ground(as_of=as_of)[0] == status


def test_an_edition_with_no_end_is_never_in_an_as_of_view(serve):
    c = serve(ret=FakeRetriever([hit(1, 0.9, superseded_by="b")])).client
    assert c.ground(as_of="2026-06-01")[0] == 503
    assert c.ground(include_superseded=True)[0] == 200


def test_the_answerability_gate_is_skipped_for_past_requests_and_logged(serve, log_lines):
    scorer = FakeScorer([-9.0, -9.0])
    gate = ScorerGate(scorer, 0.0)
    config = {"answerability": Answerability("unused", 0.0, BASE_MODEL)}
    c = serve(config, FakeRetriever([hit(1, 0.9), hit(2, 0.8)]), gate=gate).client
    assert c.ground()[2]["reason"] == "below_gate" and len(scorer.calls) == 1
    for view in ({"include_superseded": True}, {"as_of": "2026-06-01"}):
        assert c.ground(**view)[2]["status"] == "found"
    assert len(scorer.calls) == 1
    assert sum("gate=skipped_past" in x for x in log_lines()) == 2


def test_a_retain_put_over_http_keeps_a_and_a_past_question_finds_it(ingest, put_body):  # noqa: F811
    server = ingest()
    assert put(server, "a", put_body, effective_date="2025-01-01")[0] == 200
    bad = put(server, "b", put_body, FEE_B, supersedes=["a"], keep_superseded="true")
    assert bad[0] == 422 and bad[2]["field"] == "keep_superseded"
    status, _, state = put(
        server, "b", put_body, FEE_B, supersedes=["a"], keep_superseded=True,
        effective_date="2026-01-01",
    )  # fmt: skip
    assert status == 200 and state["superseded_by"] is None
    a = server.client.request("GET", "/v1/documents/a", token=WRITE)[2]
    assert (a["state"], a["superseded_by"], a["valid_until"]) == ("indexed", "b", "2026-01-01")
    again = put(server, "a", put_body, effective_date="2025-01-01", revision=2)
    assert (again[0], again[2]["error"]) == (409, "superseded")
    ids = lambda **view: {  # noqa: E731
        e["document_id"] for e in server.client.ground(query=QUERY, **view)[2]["evidence"]
    }
    assert ids() == {"b"} and ids(include_superseded=True) == {"a", "b"}
    assert ids(as_of="2025-06-01") == {"a"}


def test_a_retained_superseded_edition_can_be_withdrawn(ingest, put_body):  # noqa: F811
    server = ingest()
    assert put(server, "a", put_body, effective_date="2025-01-01")[0] == 200
    put(server, "b", put_body, FEE_B, supersedes=["a"], keep_superseded=True,
        effective_date="2026-01-01")  # fmt: skip
    version = lambda: server.client.request("GET", "/v1/capabilities")[2]["index_version"]  # noqa: E731
    before = version()
    status, _, gone = server.client.request("DELETE", "/v1/documents/a", token=WRITE)
    assert (status, gone["state"]) == (200, "withdrawn") and version() != before
    got = server.client.request("GET", "/v1/documents/a", token=WRITE)[2]
    assert got["state"] == "withdrawn"
    ids = lambda **view: {  # noqa: E731
        e["document_id"] for e in server.client.ground(query=QUERY, **view)[2]["evidence"]
    }
    assert ids() == {"b"} and ids(include_superseded=True) == {"b"}
    assert ids(as_of="2025-06-01") == set()
    again = put(server, "a", put_body, effective_date="2025-01-01", revision=2)
    assert (again[0], again[2]["error"]) == (409, "withdrawn")

"""Contract v0.6 over HTTP: latency, shed (429 busy), timings, and the capabilities fields."""

import json
import threading
import time
from http.client import HTTPConnection

from citemind.provider.server.latency import Latency

from .conftest import BASE, TOKEN, FakeRetriever, hit


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def caps(server):
    return server.client.request("GET", "/v1/capabilities")[2]


def test_capabilities_declare_0_6_without_model_resident(serve):
    c = caps(serve(max_concurrency=3))
    assert c["contract"] == "0.6"
    assert c["supports"]["shed"] is True and c["supports"]["timings"] is True
    assert c["supports"]["evidence_budget"] is False  # v0.5 budget: not built, V5-13 allows it
    lim = c["limits"]
    assert lim["model_concurrency"] == lim["max_concurrency"] == 3
    assert lim["max_inflight"] >= lim["model_concurrency"]
    assert lim["queue_max"] == c["load"]["queue_max"] == 0
    assert c["latency"]["window_s"] > 0
    assert "model_resident" not in c["latency"]


def test_latency_percentiles_only_from_20_samples():
    clock = Clock()
    lat = Latency(window_s=60, clock=clock)
    for ms in range(19):
        lat.record("found", ms)
    found = lat.snapshot()["found"]
    assert found == {"samples": 19}
    lat.record("found", 100)
    found = lat.snapshot()["found"]
    assert found["samples"] == 20 and found["p50_ms"] <= found["p95_ms"] == 18


def test_latency_forgets_samples_older_than_the_window():
    clock = Clock()
    lat = Latency(window_s=60, clock=clock)
    lat.record("none", 5)
    clock.now = 61
    assert "none" not in lat.snapshot()


def test_over_max_concurrency_is_429_busy_and_counted(serve):
    gate = threading.Event()
    ret = FakeRetriever([hit(1, 0.9)])
    ret.gate = gate
    server = serve(ret=ret, max_concurrency=1)
    first = threading.Thread(target=lambda: server.client.ground())
    first.start()
    assert ret.entered.acquire(timeout=5)
    status, headers, body = server.client.ground()
    gate.set()
    first.join(5)
    assert (status, body["error"], headers["Retry-After"]) == (429, "busy", "1")
    assert body["retry_after_ms"] == 1000
    c = caps(server)
    assert c["latency"]["sheds"] == c["load"]["shed_total"] == 1
    assert server.client.ground()[0] == 200  # the slot came back


def test_timings_only_when_asked_and_cache_is_always_miss(serve):
    server = serve()
    plain = server.client.ground()[2]
    assert "timings_ms" not in plain and "cache" not in plain
    reply = server.client.ground(timings=True, cache="bypass")[2]
    t = reply["timings_ms"]
    assert set(t) == {"retrieve", "queue", "model", "verify", "total"}
    assert all(type(v) is int and v >= 0 for v in t.values())
    parts = t["retrieve"] + t["queue"] + t["model"] + t["verify"]
    assert parts <= t["total"] and t["total"] - parts <= max(25, 0.05 * t["total"])
    assert reply["cache"] == "miss"


def test_timings_and_cache_values_are_validated(serve):
    c = serve().client
    for body in ({"timings": "yes"}, {"timings": None}, {"cache": "keep"}, {"cache": 1}):
        status, _, err = c.request("POST", "/v1/ground", {**BASE, **body})
        assert (status, err["error"]) == (422, "invalid")
        assert err["field"] in body


def test_a_spent_deadline_is_counted_and_stays_a_none(serve):
    ret = FakeRetriever([hit(1, 0.9)])
    ret.delay = 0.3
    server = serve(ret=ret)
    status, _, body = server.client.ground(deadline_ms=100)
    assert (status, body["status"], body["reason"]) == (200, "none", "deadline")
    assert caps(server)["latency"]["deadline_declines"] == 1


def test_found_and_none_are_timed_separately(serve):
    server = serve()
    server.client.ground()
    server.client.ground(query="x" * 5, labels=["other"])
    assert caps(server)["latency"]["found"]["samples"] == 1


def test_timings_total_counts_from_the_request_not_from_the_connection(serve):
    server = serve()
    conn = HTTPConnection("127.0.0.1", server.server_port)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
    try:
        conn.connect()
        time.sleep(0.4)  # the handshake and any idle wait are before the client's clock starts
        conn.request("POST", "/v1/ground", json.dumps({**BASE, "timings": True}), headers)
        reply = json.loads(conn.getresponse().read())
    finally:
        conn.close()
    assert reply["timings_ms"]["total"] < 300

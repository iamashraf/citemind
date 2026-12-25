"""A burst from one consumer reaches the HTTP layer (200 or 429); a flood is still cut at accept."""

import json
import time
from http.client import HTTPConnection

from .conftest import BASE, TOKEN

HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}


def send(conn: HTTPConnection):
    try:
        conn.request("POST", "/v1/ground", json.dumps(BASE), HEADERS)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    except OSError as err:  # a socket cut at accept: reset, broken pipe or an empty reply
        return type(err).__name__
    except Exception as err:  # http.client.RemoteDisconnected and friends
        return type(err).__name__


def open_all(port: int, n: int) -> list[HTTPConnection]:
    conns = [HTTPConnection("127.0.0.1", port, timeout=10) for _ in range(n)]
    for c in conns:
        c.connect()
    time.sleep(0.3)  # let the accept loop take every one before any request is sent
    return conns


def test_a_burst_of_three_times_max_inflight_is_never_cut(serve):
    server = serve(max_concurrency=6)  # max_inflight 6, so a burst of 18 sockets
    conns = open_all(server.server_port, 18)
    seen = [send(c) for c in conns]
    assert set(seen) <= {200, 429}, seen
    assert 200 in seen


def test_a_flood_far_above_the_cap_is_still_cut(serve):
    server = serve()  # max_connections 32
    conns = open_all(server.server_port, 60)
    seen = [send(c) for c in conns]
    assert any(s not in (200, 429) for s in seen)
    assert 200 in seen  # the guard cuts the excess, not everyone

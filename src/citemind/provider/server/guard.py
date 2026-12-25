"""Connection guards: a stalled or greedy peer must not starve the callers that work."""

import contextlib
import socket
import threading

FIRST_READ_S = 5.0  # handshake plus request line and headers, or the socket is cut
# One peer address may hold at most 3/4 of max_connections: 24 of the default 32. The only real
# consumer is one host, so a burst of 3 x max_inflight (plus handshakes in flight) must reach the
# HTTP layer and get 429 busy; a cut socket reads as a provider failure and trips its breaker.
# A flood still stops at the cap, and one peer still leaves a quarter of the sockets to others.
PEER_SHARE = (3, 4)


class Connections:
    """Open sockets, in total and per peer address."""

    def __init__(self, total: int):
        self.total, self.per_peer = total, max(1, total * PEER_SHARE[0] // PEER_SHARE[1])
        self.peers: dict[str, int] = {}
        self._lock = threading.Lock()

    def take(self, peer: str) -> bool:
        with self._lock:
            if self.peers.get(peer, 0) >= self.per_peer or sum(self.peers.values()) >= self.total:
                return False
            self.peers[peer] = self.peers.get(peer, 0) + 1
            return True

    def release(self, peer: str) -> None:
        with self._lock:
            self.peers[peer] -= 1
            if not self.peers[peer]:
                del self.peers[peer]


class FirstReadGuard:
    """For a request handler: cut the socket if a request is not fully parsed in time.

    A per-recv timeout alone lets a peer send one byte every few seconds and hold a slot.
    The first request is armed before the TLS handshake, so a silent peer is cut too.
    """

    request: socket.socket
    _guard: threading.Timer | None = None
    _served = False

    def _arm(self) -> None:
        self._guard = threading.Timer(FIRST_READ_S, self._cut)
        self._guard.daemon = True
        self._guard.start()

    def _cut(self) -> None:
        with contextlib.suppress(OSError):
            self.request.shutdown(socket.SHUT_RDWR)  # wakes a blocked recv or handshake

    def _disarm(self) -> None:
        if self._guard:
            self._guard.cancel()

    def handle_one_request(self) -> None:
        if self._served:  # the first request was armed in setup
            self._arm()
        self._served = True
        super().handle_one_request()  # type: ignore[misc]

    def parse_request(self) -> bool:
        self._disarm()
        return super().parse_request()  # type: ignore[misc]

    def finish(self) -> None:
        self._disarm()
        super().finish()  # type: ignore[misc]

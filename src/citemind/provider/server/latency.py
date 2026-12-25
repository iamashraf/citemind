"""Rolling latency per outcome, and the shed and deadline counts, for /v1/capabilities (v0.6)."""

import math
import threading
import time
from collections import deque
from collections.abc import Callable

MIN_SAMPLES = 20  # a percentile on fewer samples says nothing: the contract leaves it out


class Latency:
    def __init__(self, window_s: float = 300.0, clock: Callable[[], float] = time.monotonic):
        self.window_s, self.clock = window_s, clock
        self.sheds = self.deadline_declines = 0  # totals since start
        self._samples: dict[str, deque[tuple[float, int]]] = {}
        self._lock = threading.Lock()

    def record(self, path: str, ms: int) -> None:
        with self._lock:
            self._samples.setdefault(path, deque()).append((self.clock(), ms))

    def shed(self) -> None:
        with self._lock:
            self.sheds += 1

    def deadline_decline(self) -> None:
        with self._lock:
            self.deadline_declines += 1

    def snapshot(self) -> dict:
        """window_s, one object per path seen in the window, and the two counters."""
        with self._lock:
            floor = self.clock() - self.window_s
            out: dict = {"window_s": self.window_s}
            for path, rows in self._samples.items():
                while rows and rows[0][0] < floor:
                    rows.popleft()
                if not rows:
                    continue
                ms = sorted(m for _, m in rows)
                out[path] = {"samples": len(ms)}
                if len(ms) >= MIN_SAMPLES:
                    out[path] |= {
                        "p50_ms": ms[(len(ms) - 1) // 2],
                        "p95_ms": ms[math.ceil(0.95 * len(ms)) - 1],
                    }
            return out | {"deadline_declines": self.deadline_declines, "sheds": self.sheds}

"""The training mix: answerable pairs against decline pairs, before any training run."""

import math
from collections import Counter

from citemind.generate.records import QA

LOW, HIGH = 0.15, 0.20  # the planned share of decline pairs in the whole set


def cap(pairs: list[QA], limit: int) -> list[QA]:
    """At most limit pairs: entity and converging stay, direct and indirect keep their ratio."""
    core = [p for p in pairs if p.type.value in ("direct", "indirect")]
    rest = [p for p in pairs if p.type.value not in ("direct", "indirect")]
    room = max(0, limit - len(rest))
    if len(core) <= room:
        return pairs
    kept: list[QA] = []
    for kind in ("direct", "indirect"):
        group = [p for p in core if p.type.value == kind]
        take = round(room * len(group) / len(core))
        step = len(group) / take if take else 0
        kept += [group[int(i * step)] for i in range(take)]  # evenly spread: every chunk is kept
    keep_ids = {p.id for p in kept} | {p.id for p in rest}
    return [p for p in pairs if p.id in keep_ids]


def report(answerable: list[QA], declines: list[QA], low: float = LOW, high: float = HIGH) -> dict:
    n, d = len(answerable), len(declines)
    share = d / (n + d) if n + d else 0.0
    return {
        "answerable": n,
        "answerable_by_type": dict(Counter(p.type.value for p in answerable)),
        "declines": d,
        "decline_share": round(share, 4),
        "target_share": [low, high],
        "declines_needed": [math.ceil(low * n / (1 - low)), math.ceil(high * n / (1 - high))],
        "in_range": low <= share <= high,
    }

"""Pass 2: merge pairs that share a character, time or relationship across neighbouring chunks."""

from typing import Any

from memo.corpus import Chunk

from .generator import Generator, load_prompt, parse_pairs
from .records import QA, QAType, build

WINDOW = 2  # chunks per call


def parse_merged(obj: Any, n: int) -> list[dict[str, Any]]:
    """Keep merges that combine at least two distinct pairs numbered 1..n."""
    out = []
    for item in parse_pairs(obj, "merged_pairs"):
        src = item.get("from")
        ok = isinstance(src, list) and all(isinstance(i, int) and 1 <= i <= n for i in src)
        if ok and len(set(src)) >= 2:
            out.append({**item, "from": sorted(set(src))})
    return out


def run(gen: Generator, chunks: list[Chunk], pairs: list[QA]) -> list[QA]:
    by_chunk: dict[str, list[QA]] = {c.chunk_id: [] for c in chunks}
    for qa in pairs:
        by_chunk[qa.source_chunks[0]].append(qa)
    windows = [chunks[i : i + WINDOW] for i in range(max(1, len(chunks) - WINDOW + 1))]

    def one(window: list[Chunk]) -> list[tuple[str, str, QAType, list[str]]]:
        group = [qa for c in window for qa in by_chunk[c.chunk_id]]
        if len(group) < 2:
            return []
        listing = "\n".join(
            f"{i}. Q: {qa.question} A: {qa.answer}" for i, qa in enumerate(group, 1)
        )
        merged = gen.call(
            load_prompt("gen_consolidate", pairs=listing), lambda o: parse_merged(o, len(group))
        )
        return [
            (m["question"], m["answer"], QAType.MERGED, _sources(group[i - 1] for i in m["from"]))
            for m in merged or []
        ]

    return build(2, (row for rows in gen.map(one, windows) for row in rows))


def _sources(pairs) -> list[str]:
    return sorted({c for qa in pairs for c in qa.source_chunks})

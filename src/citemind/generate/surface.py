"""Pass 4: one call per chunk turns its verified facts into description -> who/what questions."""

from .generator import Generator, load_prompt, parse_pairs
from .records import QA, QAType, build

MAX_PAIRS = 60  # shortcut: first 60 pairs of a chunk, so a very long chunk loses its tail


def run(gen: Generator, pairs: list[QA]) -> list[QA]:
    by_chunk: dict[str, list[QA]] = {}
    for qa in pairs:
        by_chunk.setdefault(qa.source_chunks[0], []).append(qa)

    def one(item: tuple[str, list[QA]]) -> list[tuple[str, str, QAType, list[str]]]:
        chunk_id, group = item
        listing = "\n".join(f"Q: {qa.question} A: {qa.answer}" for qa in group[:MAX_PAIRS])
        found = gen.call(
            load_prompt("gen_surface", pairs=listing), lambda o: parse_pairs(o, "entity_pairs")
        )
        return [(p["question"], p["answer"], QAType.ENTITY, [chunk_id]) for p in found or []]

    return build(4, (row for rows in gen.map(one, by_chunk.items()) for row in rows))

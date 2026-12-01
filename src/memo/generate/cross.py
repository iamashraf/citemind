"""Pass 5: combine an anchor pair with pairs from other chapters into cross-chapter questions."""

import random
import re
from collections import Counter
from typing import Any

from memo.corpus import Chunk

from .generator import Generator, load_prompt, parse_pairs
from .records import QA, QAType, build

ANCHORS_PER_CHUNK = 3
SHARED_NAME = 12  # candidates picked for sharing a name with the anchor
RANDOM_OTHERS = 8  # extra candidates, so parallel-property links can show up
CROSS_TYPES = (QAType.CONVERGING_CLUES, QAType.PARALLEL_PROPERTY)
NAME = re.compile(r"\b[A-Z][a-z]{2,}\b")
WORD = re.compile(r"\b[a-z]{3,}\b")


def names(qa: QA, lowercase: set[str]) -> set[str]:
    """Capitalised words that the corpus never writes in lowercase, so not sentence openers."""
    found = NAME.findall(f"{qa.question} {qa.answer}")
    return {n for n in found if n.lower() not in lowercase}


def parse_cross(obj: Any, offered: set[str], anchor_chunk: str) -> list[dict[str, Any]]:
    out = []
    for item in parse_pairs(obj, "cross_pairs"):
        src = item.get("source_chunks")
        if (
            item.get("type") in CROSS_TYPES
            and isinstance(src, list)
            and all(isinstance(c, str) for c in src)
            and anchor_chunk in src
            and set(src) <= offered
            and len(set(src)) >= 2
        ):
            out.append({**item, "source_chunks": sorted(set(src))})
    return out


def run(gen: Generator, chunks: list[Chunk], pairs: list[QA]) -> list[QA]:
    chapter = {c.chunk_id: c.chapter for c in chunks}
    pool = [qa for qa in pairs if qa.type != QAType.ENTITY]
    lowercase = set(WORD.findall(" ".join(c.text for c in chunks)))
    pair_names = {qa.id: names(qa, lowercase) for qa in pool}
    doc_freq = Counter(n for ns in pair_names.values() for n in ns)
    rng = random.Random(0)

    by_chunk: dict[str, list[QA]] = {}
    for qa in pool:
        by_chunk.setdefault(qa.source_chunks[0], []).append(qa)
    anchors = [
        qa
        for group in by_chunk.values()
        for qa in rng.sample(group, min(ANCHORS_PER_CHUNK, len(group)))
    ]
    plans = [(qa, _candidates(qa, pool, pair_names, doc_freq, chapter, rng)) for qa in anchors]

    def one(plan: tuple[QA, list[QA]]) -> list[tuple[str, str, QAType, list[str]]]:
        anchor, others = plan
        if not others:
            return []
        offered = {c for qa in [anchor, *others] for c in qa.source_chunks}
        prompt = load_prompt(
            "gen_cross", anchor=_label(anchor), candidates="\n".join(map(_label, others))
        )
        found = gen.call(prompt, lambda o: parse_cross(o, offered, anchor.source_chunks[0]))
        return [
            (m["question"], m["answer"], QAType(m["type"]), m["source_chunks"]) for m in found or []
        ]

    return build(5, (row for rows in gen.map(one, plans) for row in rows))


def _candidates(anchor, pool, pair_names, doc_freq, chapter, rng) -> list[QA]:
    other = [qa for qa in pool if chapter[qa.source_chunks[0]] != chapter[anchor.source_chunks[0]]]
    mine = pair_names[anchor.id]
    score = {qa.id: sum(1 / doc_freq[n] for n in mine & pair_names[qa.id]) for qa in other}
    ranked = sorted((qa for qa in other if score[qa.id]), key=lambda qa: -score[qa.id])
    linked = _distinct_answers(ranked)[:SHARED_NAME]
    taken = {_key(qa) for qa in linked}
    rest = _distinct_answers(qa for qa in other if _key(qa) not in taken)
    return linked + rng.sample(rest, min(RANDOM_OTHERS, len(rest)))


def _key(qa: QA) -> str:
    return qa.answer.strip().lower()


def _distinct_answers(qas) -> list[QA]:
    """The first pair for each answer, so paraphrases of one fact take one candidate slot."""
    first: dict[str, QA] = {}
    for qa in qas:
        first.setdefault(_key(qa), qa)
    return list(first.values())


def _label(qa: QA) -> str:
    return f"[{qa.source_chunks[0]}] Q: {qa.question} A: {qa.answer}"

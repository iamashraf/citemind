"""Remove near-duplicate questions and build the final training file."""

import math
import re
from collections import defaultdict
from pathlib import Path

from .records import QA, figures, read_qa, write_qa

THRESHOLD = 0.85  # Jaccard overlap of question words
ANSWER_THRESHOLD = 0.5  # same-question pairs with less answer overlap are different facts


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9']+", text.lower()))


def similar(a: frozenset[str], b: frozenset[str], threshold: float) -> bool:
    return len(a & b) / len(a | b) >= threshold if a | b else True


def dedupe(records: list[QA]) -> list[QA]:
    """Keep the first of each group of near-identical question and answer pairs.

    Only questions sharing one of the new question's rarest words are compared, so this stays
    fast at ten thousand pairs. A match at THRESHOLD lacks at most len(w) - ceil(THRESHOLD * len(w))
    of the new words, so probing one more than that finds every match.
    """
    kept: list[QA] = []
    kept_words: list[frozenset[str]] = []
    kept_answers: list[frozenset[str]] = []
    kept_figures: list[tuple[set[float], set[float]]] = []
    index: dict[str, list[int]] = defaultdict(list)
    for qa in records:
        w = words(qa.question)
        probe = sorted(w, key=lambda x: len(index[x]))[: len(w) - math.ceil(THRESHOLD * len(w)) + 1]
        near = {i for x in probe for i in index[x]}
        answer = words(qa.answer)
        numbers = (figures(qa.question), figures(qa.answer))
        if any(
            numbers == kept_figures[i]
            and similar(w, kept_words[i], THRESHOLD)
            and similar(answer, kept_answers[i], ANSWER_THRESHOLD)
            for i in near
        ):
            continue
        for x in w:
            index[x].append(len(kept))
        kept.append(qa)
        kept_words.append(w)
        kept_answers.append(answer)
        kept_figures.append(numbers)
    return kept


def build_final(qa_dir: Path) -> list[QA]:
    """Verified, entity and cross pairs (whichever files exist), deduped, renumbered."""
    records = [
        qa
        for n in (3, 4, 5)
        if (path := qa_dir / f"pass{n}.jsonl").exists()
        for qa in read_qa(path)
    ]
    final = dedupe(records)
    for i, qa in enumerate(final, 1):
        qa.id = f"qa_{i:06d}"
    write_qa(qa_dir / "final.jsonl", final)
    return final

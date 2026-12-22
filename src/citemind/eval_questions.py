"""Load eval questions and the plain-text checks used on answers."""

import json
from pathlib import Path
from typing import Any

from citemind.corpus import Chunk

EVAL_DIR = Path("data/eval")
NOT_STATED = "Not stated in the documents."


def eval_path(split: str) -> Path:
    return EVAL_DIR / f"answers_{split}.jsonl"


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Synapse records plus the fields the systems and judge use: type, gold_answer, chapters.

    A references_<split>.jsonl file beside the questions gives the judge a full answer to compare
    with; must_contain stays the strict score."""
    refs_path = path.with_name(path.name.replace("answers_", "references_"))
    refs = {}
    if refs_path != path and refs_path.exists():
        rows = (json.loads(line) for line in refs_path.read_text().splitlines() if line)
        refs = {r["id"]: r["reference"] for r in rows}
    questions = []
    for line in path.read_text().splitlines():
        if line:
            q = json.loads(line)
            q["type"] = q["kind"] if q["must_contain"] else "unanswerable"
            q["gold_answer"] = refs.get(q["id"]) or "; ".join(q["must_contain"]) or NOT_STATED
            q["chapters"] = q["docs"]
            questions.append(q)
    return questions


def chapter_chunks(chunks: list[Chunk], chapters: list[str]) -> list[Chunk]:
    """Chunks of the given documents (Chunk.chapter is the document stem)."""
    return [c for c in chunks if c.chapter in chapters]


def contains_all(answer: str, must_contain: list[str]) -> bool:
    """Plain substring match after lowercasing and collapsing whitespace."""

    def norm(text: str) -> str:
        return " ".join(text.lower().split())

    return all(norm(m) in norm(answer) for m in must_contain)

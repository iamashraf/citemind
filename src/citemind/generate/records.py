"""The QA record shared by every generation pass, and its JSONL files."""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

QA_DIR = Path("data/qa")

# A question or answer that points at the source instead of standing alone.
LEAK = re.compile(
    r"\bc_\d{2,}\b"
    r"|\b(?:excerpts?|as mentioned)\b"
    r"|\bthe (?:passage|text) (?:says|states|mentions)\b|\bthis passage\b"
    r"|\baccording to the text\b",
    re.I,
)
# A person or source named only by description, which cannot stand alone in a question.
BARE = re.compile(
    r"\bthe (?:(?:young|old|little|tall|strange) )?"
    r"(?:woman|man|girl|lady|boy|fellow|visitor|stranger)\b|\bthe passage\b",
    re.I,
)
NAME = re.compile(r"\b[A-Z][a-z]+")  # applied after the question's first word
REFUSAL = re.compile(r"\bdoes not (?:mention|say|state)\b", re.I)
MAX_ANSWER_WORDS = 40


class QAType(StrEnum):
    DIRECT = "direct"
    INDIRECT = "indirect"
    MERGED = "merged"
    ENTITY = "entity"
    CONVERGING_CLUES = "converging_clues"
    PARALLEL_PROPERTY = "parallel_property"
    DECLINE = "decline"  # a near-miss question the documents do not answer


@dataclass
class QA:
    id: str
    question: str
    answer: str
    type: QAType
    source_chunks: list[str]
    pass_no: int

    def to_json(self) -> str:
        d = {"id": self.id, "question": self.question, "answer": self.answer}
        d |= {"type": self.type.value, "source_chunks": self.source_chunks, "pass": self.pass_no}
        return json.dumps(d)

    @classmethod
    def from_json(cls, line: str) -> QA:
        d = json.loads(line)
        return cls(
            d["id"], d["question"], d["answer"], QAType(d["type"]), d["source_chunks"], d["pass"]
        )


def figures(text: str) -> set[float]:
    """Every number written in digits, so "£1,000.00" and "1000" are the same figure."""
    return {float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def is_clean(question: str, answer: str) -> bool:
    """False for a leak, or for a bare description in a question that names nobody."""
    bare = BARE.search(question) and not NAME.search(question.partition(" ")[2])
    return not (LEAK.search(question) or LEAK.search(answer) or bare)


def read_qa(path: Path) -> list[QA]:
    return [QA.from_json(line) for line in path.read_text().splitlines() if line]


def write_qa(path: Path, records: list[QA]) -> None:
    """Write atomically so an interrupted run never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(r.to_json() + "\n" for r in records))
    tmp.replace(path)


def build(pass_no: int, rows: Iterable[tuple[str, str, QAType, list[str]]]) -> list[QA]:
    """Number rows as records, dropping leaks, refusals and answers over MAX_ANSWER_WORDS."""
    kept = [(q.strip(), a.strip(), t, src) for q, a, t, src in rows]
    kept = [
        r
        for r in kept
        if is_clean(r[0], r[1])
        and len(r[1].split()) <= MAX_ANSWER_WORDS
        and not REFUSAL.search(r[1])
    ]
    return [
        QA(f"p{pass_no}_{i:06d}", q, a, t, src, pass_no) for i, (q, a, t, src) in enumerate(kept, 1)
    ]

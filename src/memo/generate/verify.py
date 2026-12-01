"""Pass 3: keep a pair only if it stands alone; fix it from its source chunks, else drop it."""

from dataclasses import replace
from typing import Any

from memo.corpus import Chunk

from .generator import Generator, load_prompt
from .records import QA, is_clean

MAX_FIX_ATTEMPTS = 5


def parse_check(obj: Any) -> bool:
    if not isinstance(obj["is_self_contained"], bool):
        raise ValueError("is_self_contained is not a boolean")
    return obj["is_self_contained"]


def parse_fix(obj: Any) -> tuple[str, str]:
    q, a = obj["question"], obj["answer"]
    if not (isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip()):
        raise ValueError("fix needs a non-empty question and answer")
    return q.strip(), a.strip()


def standalone(gen: Generator, q: str, a: str) -> bool:
    prompt = load_prompt("gen_check", question=q, answer=a)
    return is_clean(q, a) and gen.call(prompt, parse_check, temperature=0) is True


def keep_standalone(gen: Generator, pairs: list[QA]) -> list[QA]:
    """Check each pair once and drop the failures, with no fix attempts."""
    ok = gen.map(lambda qa: standalone(gen, qa.question, qa.answer), pairs)
    return [qa for qa, good in zip(pairs, ok, strict=True) if good]


def run(gen: Generator, chunks: list[Chunk], pairs: list[QA]) -> list[QA]:
    text = {c.chunk_id: c.text for c in chunks}

    def one(qa: QA) -> QA | None:
        q, a = qa.question, qa.answer
        source = "\n\n".join(text[c] for c in qa.source_chunks)
        for attempt in range(MAX_FIX_ATTEMPTS + 1):
            if standalone(gen, q, a):
                return replace(qa, question=q, answer=a, pass_no=3)
            if attempt < MAX_FIX_ATTEMPTS:
                prompt = load_prompt("gen_fix", source=source, question=q, answer=a)
                fixed = gen.call(prompt, parse_fix, salt=attempt + 1) or (q, a)
                if fixed == (q, a):
                    break  # the fix has nothing to add; more tries repeat it
                q, a = fixed
        return None

    return [qa for qa in gen.map(one, pairs) if qa]

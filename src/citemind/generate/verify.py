"""Pass 3: keep a pair only if it stands alone; fix it from its source chunks, else drop it."""

import re
from dataclasses import replace
from typing import Any

from citemind.corpus import Chunk

from .generator import Generator, earlier_text, load_prompt
from .records import QA, is_clean

MAX_FIX_ATTEMPTS = 5


def parse_check(obj: Any) -> tuple[bool, str]:
    """Return the verdict and the checker's stated problem."""
    if not isinstance(obj["is_self_contained"], bool):
        raise ValueError("is_self_contained is not a boolean")
    return obj["is_self_contained"], str(obj.get("problem", "none"))


def parse_fix(obj: Any) -> tuple[str, str]:
    q, a = obj["question"], obj["answer"]
    if not (isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip()):
        raise ValueError("fix needs a non-empty question and answer")
    return q.strip(), a.strip()


def invented_names(question: str, answer: str, allowed: str) -> set[str]:
    """Capitalised words in a rewrite that appear nowhere in `allowed` (the question's first
    word is skipped: it is a question word, not a name)."""
    known = {w.lower() for w in re.findall(r"[A-Za-z]+", allowed)}
    words = re.findall(r"\b[A-Z][a-z]+", question.split(None, 1)[1] if " " in question else "")
    words += re.findall(r"\b[A-Z][a-z]+", answer)
    return {w.lower() for w in words} - known


def check(gen: Generator, q: str, a: str) -> tuple[bool, str]:
    if not is_clean(q, a):
        return False, "the pair points at its source or names a person only by description"
    prompt = load_prompt("gen_check", question=q, answer=a)
    return gen.call(prompt, parse_check, temperature=0) or (False, "no verdict")


def standalone(gen: Generator, q: str, a: str) -> bool:
    return check(gen, q, a)[0]


def keep_standalone(gen: Generator, pairs: list[QA]) -> list[QA]:
    """Check each pair once and drop the failures, with no fix attempts."""
    ok = gen.map(lambda qa: standalone(gen, qa.question, qa.answer), pairs)
    return [qa for qa, good in zip(pairs, ok, strict=True) if good]


def run(gen: Generator, chunks: list[Chunk], pairs: list[QA]) -> list[QA]:
    text = {c.chunk_id: c.text for c in chunks}
    earlier = earlier_text(chunks)

    def one(qa: QA) -> QA | None:
        q, a = qa.question, qa.answer
        source = "\n\n".join(text[c] for c in qa.source_chunks)
        context = earlier[qa.source_chunks[0]]
        for attempt in range(MAX_FIX_ATTEMPTS + 1):
            ok, problem = check(gen, q, a)
            if ok:
                return replace(qa, question=q, answer=a, pass_no=3)
            if attempt < MAX_FIX_ATTEMPTS:
                prompt = load_prompt(
                    "gen_fix", source=source, context=context, problem=problem, question=q, answer=a
                )
                fixed = gen.call(prompt, parse_fix, salt=attempt + 1) or (q, a)
                if fixed == (q, a):
                    break  # the fix has nothing to add; more tries repeat it
                if invented_names(*fixed, f"{source} {context} {q} {a}"):
                    break  # the source gives no such name, so the rewrite made it up
                q, a = fixed
        return None

    return [qa for qa in gen.map(one, pairs) if qa]

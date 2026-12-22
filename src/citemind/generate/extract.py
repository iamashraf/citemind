"""Pass 1: direct and indirect question and answer pairs from each chunk."""

from citemind.corpus import Chunk

from .generator import Generator, earlier_text, load_prompt, parse_pairs
from .records import QA, QAType, build

KINDS = {"direct": QAType.DIRECT, "indirect": QAType.INDIRECT}


def run(gen: Generator, chunks: list[Chunk], samples: int = 1) -> list[QA]:
    """`samples` > 1 asks each prompt again for new questions (a different salt each time)."""
    earlier = earlier_text(chunks)

    def one(chunk: Chunk) -> list[tuple[str, str, QAType, list[str]]]:
        rows = []
        for kind, qa_type in KINDS.items():
            prompt = load_prompt(
                f"gen_extract_{kind}", chunk=chunk.text, context=earlier[chunk.chunk_id]
            )
            for salt in range(samples):
                pairs = gen.call(prompt, lambda o: parse_pairs(o, "qa_pairs"), salt=salt)
                for p in pairs or []:
                    rows.append((p["question"], p["answer"], qa_type, [chunk.chunk_id]))
        return rows

    return build(1, (row for rows in gen.map(one, chunks) for row in rows))

"""Run the generation passes in order, each reading the previous pass's file."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path

from citemind.corpus import Chunk

from . import consolidate, cross, extract, surface, verify
from .dedupe import build_final
from .generator import Generator
from .records import QA, read_qa, write_qa


def _read(qa_dir: Path, n: int) -> list[QA]:
    return read_qa(qa_dir / f"pass{n}.jsonl")


def _to_verify(qa_dir: Path) -> list[QA]:
    """Pass 1 pairs, plus pass 2's when that optional pass has been run."""
    merged = qa_dir / "pass2.jsonl"
    return _read(qa_dir, 1) + (read_qa(merged) if merged.exists() else [])


OPTIONAL = {2}  # skipped unless asked for with `citemind gen --pass 2`


# pass number -> function(gen, chunks, qa_dir) returning that pass's records
PASSES: dict[int, Callable[[Generator, list[Chunk], Path], list[QA]]] = {
    1: lambda gen, chunks, d: extract.run(gen, chunks),
    2: lambda gen, chunks, d: consolidate.run(gen, chunks, _read(d, 1)),
    3: lambda gen, chunks, d: verify.run(gen, chunks, _to_verify(d)),
    4: lambda gen, chunks, d: verify.keep_standalone(gen, surface.run(gen, _read(d, 3))),
    5: lambda gen, chunks, d: verify.keep_standalone(gen, cross.run(gen, chunks, _read(d, 3))),
}


def counts(records: list[QA]) -> str:
    by_type = Counter(r.type.value for r in records)
    return f"{len(records)} ({', '.join(f'{t} {n}' for t, n in sorted(by_type.items()))})"


def run(
    gen: Generator, chunks: list[Chunk], qa_dir: Path, only: int | None = None, samples: int = 1
) -> list[str]:
    """Run one pass or all, rebuild final.jsonl, and return the report lines."""
    report = []
    for n in [only] if only else [n for n in PASSES if n not in OPTIONAL]:
        records = extract.run(gen, chunks, samples) if n == 1 else PASSES[n](gen, chunks, qa_dir)
        write_qa(qa_dir / f"pass{n}.jsonl", records)
        report.append(f"pass {n}: {counts(records)}")
        if n == 3:
            before = len(_to_verify(qa_dir))
            rate = 1 - len(records) / before if before else 0
            report.append(f"pass 3 drop rate: {rate:.1%} of {before}")
    if (qa_dir / "pass3.jsonl").exists():
        report.append(f"final: {counts(build_final(qa_dir))}")
    if gen.skipped:
        report.append(f"skipped calls (bad output after retries): {len(gen.skipped)}")
    return report

"""Answerable pairs from a bundle snapshot: the five-pass pipeline with the same guards as decline.

The snapshot hash is checked first, every prompt is token-counted before the call, pairs that repeat
a held-out question are dropped, and so is any pair that names something the bundle never mentions.
"""

import json
import re
from collections import Counter
from pathlib import Path

from citemind import corpus
from citemind.generate import run as passes
from citemind.generate.decline import read_docs
from citemind.generate.generator import Generator
from citemind.generate.records import QA, read_qa, write_qa
from citemind.heldout import drop_heldout, snapshot_hash

_TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]*|[.!?:]")


def bundle_vocab(docs: dict[str, str]) -> set[str]:
    return {w.lower() for text in docs.values() for w in _TOKEN.findall(text) if w not in ".!?:"}


def outside_names(text: str, vocab: set[str]) -> set[str]:
    """Capitalised words, not at the start of a sentence, that the bundle never uses."""
    out, start = set(), True
    for token in _TOKEN.findall(text):
        if token in ".!?:":
            start = True
            continue
        if not start and token[0].isupper() and len(token) > 1 and token.lower() not in vocab:
            out.add(token)
        start = False
    return out


def trim_extracted(out: Path, limit: int | None) -> list[str]:
    """Keep an evenly spread limit of the extracted pairs: every chunk stays, verify costs less."""
    path = out / "pass1.jsonl"
    pairs = read_qa(path)
    if not limit or len(pairs) <= limit:
        return []
    write_qa(out / "pass1.full.jsonl", pairs)
    step = len(pairs) / limit
    write_qa(path, [pairs[int(i * step)] for i in range(limit)])
    return [f"extracted {len(pairs)}, verifying an even {limit}"]


def run(
    gen: Generator,
    bundle: Path,
    out: Path,
    held: dict[str, list[str]],
    size: int,
    overlap: int,
    expect_hash: str | None = None,
    stats: dict | None = None,
    pre_verify: int | None = None,
) -> dict:
    """Write out/answerable.jsonl and out/record.json. gen should wrap its client in Counted."""
    digest = snapshot_hash(bundle)
    if expect_hash and digest != expect_hash:
        raise ValueError(f"snapshot is {digest}, expected {expect_hash}")
    docs = read_docs(bundle)
    folder = out / "docs"  # the bodies without front matter, so a chunk holds only document text
    skipped = [rel for rel in docs if Path(rel).name == "index.md"]  # link lists, no facts
    for rel, text in docs.items():
        if rel in skipped:
            continue
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    chunks = corpus.build_chunks(folder, size, overlap)
    report = passes.run(gen, chunks, out, only=1)
    report += trim_extracted(out, pre_verify)
    for n in (3, 4, 5):  # verification is one call per pair: it only sees the trimmed set
        report += passes.run(gen, chunks, out, only=n)
    final = read_qa(out / "final.jsonl") if (out / "final.jsonl").exists() else []
    kept, removed = drop_heldout(final, held)
    vocab = bundle_vocab(docs)
    pairs: list[QA] = []
    leaked: Counter = Counter()
    for pair in kept:
        names = outside_names(pair.question, vocab) | outside_names(pair.answer, vocab)
        leaked.update(names)
        if not names:
            pairs.append(pair)
    write_qa(out / "answerable.jsonl", pairs)
    record = {
        "snapshot_hash": digest,
        "documents": len(docs),
        "indexes_skipped": len(skipped),
        "chunks": len(chunks),
        "passes": report,
        "final": len(final),
        "removed_by_heldout": dict(removed),
        "removed_outside_bundle": len(kept) - len(pairs),
        "outside_names": dict(leaked.most_common(20)),
        "kept": len(pairs),
        "by_type": dict(Counter(p.type.value for p in pairs)),
        "model": gen.client.model,
        "skipped_calls": list(gen.skipped),
        **(stats or {}),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    return record

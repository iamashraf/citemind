"""Keep evaluation questions out of the training pairs, and name the snapshot a run trained on."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from citemind.generate.records import QA
from citemind.train import near_match


def snapshot_hash(folder: Path) -> str:
    """citetrail's Bundle.index_version: sha256 over "<path>\0<text>\0" of each *.md, sorted.

    Dot-directories are skipped and no newline translation is done, as citetrail does.
    """
    h = hashlib.sha256()
    for file in sorted(folder.rglob("*.md")):
        rel = file.relative_to(folder)
        if any(p.startswith(".") for p in rel.parts):
            continue
        h.update(f"{rel.as_posix()}\0{file.read_bytes().decode()}\0".encode())
    return h.hexdigest()


def load_questions(paths: list[Path]) -> dict[str, list[str]]:
    """Source file name -> its questions. Every file is one JSON object per line with "question"."""
    out = {}
    for path in paths:
        rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
        out[str(path)] = [r["question"] for r in rows]
    return out


def stamp_exclusions(record_path: Path, files: list[Path]) -> dict:
    """Put each exclusion file's sha256 and question count in the run record (auditable drop)."""
    record = json.loads(record_path.read_text())
    record["exclusion_files"] = {
        str(f): {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "questions": len(qs)}
        for f, qs in zip(files, load_questions(files).values(), strict=True)
    }
    record_path.write_text(json.dumps(record, indent=1))
    return record


def drop_heldout(pairs: list[QA], held: dict[str, list[str]]) -> tuple[list[QA], Counter]:
    """Pairs whose question near-matches (train.near_match) any held-out question are removed.

    Returns the kept pairs and, per source file, how many pairs it removed.
    """
    # shortcut: token F1 >= 0.8 misses looser paraphrases; use embeddings if the held-out set grows
    kept, removed = [], Counter()
    for pair in pairs:
        hit = next(
            (src for src, qs in held.items() if any(near_match(pair.question, q) for q in qs)), None
        )
        if hit:
            removed[hit] += 1
        else:
            kept.append(pair)
    return kept, removed

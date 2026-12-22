"""Tell whether the trained Memory still matches the corpus it learned from."""

import hashlib
import json
from pathlib import Path


def corpus_hash(folder: Path) -> str:
    """sha256 over sorted relative names and bytes of the *.md files under folder.

    Those are the files corpus.build_chunks and the provider read; any other file is ignored.
    """
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*.md") if p.is_file()):
        h.update(path.relative_to(folder).as_posix().encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def memory_is_stale(run_dir: Path, corpus_folder: Path) -> bool:
    """True when the run has no stored corpus hash or the corpus changed since training."""
    try:
        trained = json.loads((run_dir / "metrics.json").read_text()).get("corpus_hash")
    except OSError, json.JSONDecodeError, AttributeError:  # AttributeError: not a JSON object
        return True
    return trained != corpus_hash(corpus_folder)

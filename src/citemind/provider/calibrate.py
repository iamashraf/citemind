"""citemind calibrate: measure min_score and low_confidence_score on the tune questions.

Prints a YAML snippet for config.yaml and writes nothing.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx
import numpy as np
import typer

from citemind.config import DEFAULT_PATH, load_config
from citemind.llm import Embedder, OllamaClient
from citemind.provider.snapshot import Snapshot, build_snapshot
from citemind.provider.spans import normalise
from citemind.provider.subspans import SCHEME

TUNE_PATH = Path("data/eval/answers_tune.jsonl")
LABELS = frozenset({"public", "verified"})  # what Synapse sends
K = 5


@dataclass(frozen=True)
class Question:
    kind: str
    top_score: float
    answerable: bool
    hit_at_k: bool  # an answering span is in the top K


def load_questions(path: Path) -> list[dict]:
    """The held-out set is never read: it would tune the gate on the test."""
    if "heldout" in str(path).lower() or "heldout" in str(path.resolve()).lower():
        raise ValueError(f"refusing to read {path}: calibrate uses the tune set only")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(r.get("split") != "tune" for r in rows):
        raise ValueError(f"{path} holds rows that are not split=tune")
    return rows


def measure(rows: list[dict], snapshot: Snapshot, embedder: Embedder) -> list[Question]:
    vectors = embedder.embed([r["question"] for r in rows])
    visible = [s for s in snapshot.spans if s.labels and s.labels <= LABELS and not s.superseded_by]
    out = []
    for row, vector in zip(rows, vectors, strict=True):
        hits = snapshot.search(vector, LABELS, K)
        needles = [normalise(t).casefold() for t in row["must_contain"]]
        answering = {
            (s.doc_id, s.n)
            for s in visible
            if needles and all(n in normalise(s.text).casefold() for n in needles)
        }
        out.append(
            Question(
                kind=row["kind"],
                top_score=hits[0][1] if hits else 0.0,
                answerable=bool(answering),
                hit_at_k=any((s.doc_id, s.n) in answering for s, _ in hits),
            )
        )
    return out


def thresholds(questions: list[Question]) -> tuple[float, float]:
    """min_score keeps 90 percent of the answerable questions; low_confidence_score is their p75."""
    scores = sorted(q.top_score for q in questions if q.answerable)
    if not scores:
        raise ValueError("no answerable question: nothing to calibrate on")
    return scores[len(scores) // 10], float(np.percentile(scores, 75))


def report(questions: list[Question], min_score: float, low: float, model: str = "") -> str:
    kinds = defaultdict(list)
    for q in questions:
        kinds[q.kind].append(q)
    lines = ["kind            n  answerable  recall@5-at-gate  false-found"]
    for kind, qs in sorted(kinds.items()):
        ans = [q for q in qs if q.answerable]
        found = sum(q.hit_at_k and q.top_score >= min_score for q in ans)
        false = sum(q.top_score >= min_score for q in qs if not q.answerable)
        recall = f"{found}/{len(ans)}" if ans else "-"
        negatives = len(qs) - len(ans)
        fa = f"{false}/{negatives}" if negatives else "-"
        lines.append(f"{kind:<14}{len(qs):>3}{len(ans):>12}{recall:>18}{fa:>13}")
    lines += [
        "",
        "provider:",
        f"  min_score: {min_score:.4f}",
        f"  low_confidence_score: {low:.4f}",
        f"  calibrated_model: {model}",
        f"  calibrated_scheme: {SCHEME}",
    ]
    return "\n".join(lines)


def calibrate(
    config: Annotated[Path, typer.Option(help="Config file.")] = DEFAULT_PATH,
    questions: Annotated[Path, typer.Option(help="Tune questions (never the held-out set).")] = (
        TUNE_PATH
    ),
) -> None:
    """Measure the gate on the tune questions and print the provider thresholds to paste."""
    cfg = load_config(config)
    try:
        rows = load_questions(questions)
        embedder = OllamaClient(cfg.rag.embedding_model)
        snapshot = build_snapshot(Path(cfg.corpus.path), embedder)
        measured = measure(rows, snapshot, embedder)
        min_score, low = thresholds(measured)
    except (ValueError, OSError, httpx.HTTPError) as err:
        typer.echo(f"Cannot calibrate: {err}", err=True)
        raise typer.Exit(1) from err
    typer.echo(report(measured, min_score, low, cfg.rag.embedding_model))

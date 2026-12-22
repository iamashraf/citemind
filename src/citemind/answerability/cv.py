"""Out-of-fold scores: every document is scored by a model that never trained on it."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

FOLDS = 5
SEED = 11


class Model(Protocol):
    def predict(self, items: list[tuple[str, str]]) -> list[float]:
        """One raw logit per (question, span id)."""
        ...

    def save(self, path: Path) -> None: ...


class Trainer(Protocol):
    def fit(self, pairs: list[dict]) -> Model:
        """A new model trained on pairs from the base model."""
        ...


@dataclass(frozen=True)
class Oof:
    pairs: list[float]  # one logit per training pair
    retr: list[list[float]]  # per retrieval row, one logit per span in its top list


def fold_of(docs: set[str], folds: int) -> dict[str, int]:
    """Whole documents go to one fold, so a model never sees a document it is scored on."""
    if len(docs) < folds:
        raise ValueError(f"{len(docs)} documents cannot fill {folds} folds")
    order = np.random.default_rng(SEED).permutation(sorted(docs))
    return {str(d): i % folds for i, d in enumerate(order)}


def cross_validate(
    pairs: list[dict], retr: list[dict], trainer: Trainer, folds: int = FOLDS
) -> Oof:
    fold = fold_of({p["doc"] for p in pairs} | {r["doc"] for r in retr}, folds)
    out = Oof([0.0] * len(pairs), [[] for _ in retr])
    for f in range(folds):
        model = trainer.fit([p for p in pairs if fold[p["doc"]] != f])
        mine = [i for i, p in enumerate(pairs) if fold[p["doc"]] == f]
        scores = model.predict([(pairs[i]["q"], pairs[i]["span"]) for i in mine])
        for i, s in zip(mine, scores, strict=True):
            out.pairs[i] = s
        rows = [i for i, r in enumerate(retr) if fold[r["doc"]] == f]
        items = [(retr[i]["q"], sid) for i in rows for sid in retr[i]["top"]]
        scores = model.predict(items)
        at = 0
        for i in rows:
            n = len(retr[i]["top"])
            out.retr[i] = scores[at : at + n]
            at += n
        del model  # one model in memory at a time
    return out

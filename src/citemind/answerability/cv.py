"""Out-of-fold scores: a question is scored by a model that never saw its document.

The split is by document, for questions and for spans. A fold's model trains on no pair whose
question or span belongs to a held-out document, so held-out spans are never seen as negatives.
A retrieval row's top spans can still belong to other folds' documents, which the model did train
on as sections. Oof.held records which top spans are held out; the build reports the share.
"""

from dataclasses import dataclass, field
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
    held: list[list[bool]] = field(default_factory=list)  # per top span: its document was held out


def span_doc(span: str) -> str:
    return span.rsplit("#s", 1)[0]


def fold_of(docs: set[str], folds: int) -> dict[str, int]:
    """Whole documents go to one fold, so a model never sees a document it is scored on."""
    if len(docs) < folds:
        raise ValueError(f"{len(docs)} documents cannot fill {folds} folds")
    order = np.random.default_rng(SEED).permutation(sorted(docs))
    return {str(d): i % folds for i, d in enumerate(order)}


def cross_validate(
    pairs: list[dict], retr: list[dict], trainer: Trainer, folds: int = FOLDS
) -> Oof:
    docs = {p["doc"] for p in pairs} | {span_doc(p["span"]) for p in pairs}
    docs |= {r["doc"] for r in retr} | {span_doc(s) for r in retr for s in r["top"]}
    fold = fold_of(docs, folds)
    out = Oof([0.0] * len(pairs), [[] for _ in retr], [[] for _ in retr])
    for f in range(folds):
        train = [p for p in pairs if f not in (fold[p["doc"]], fold[span_doc(p["span"])])]
        model = trainer.fit(train)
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
            out.held[i] = [fold[span_doc(s)] == f for s in retr[i]["top"]]
            at += n
        del model  # one model in memory at a time
    return out

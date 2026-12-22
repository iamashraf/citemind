"""Clean the pairs with out-of-fold scores, then freeze the gate threshold from them."""

import math
from dataclasses import dataclass

from citemind.answerability.cv import Oof
from citemind.provider.server.ground import GATE_SPANS

# probabilities from models that never saw the question's document
DROP_POS_BELOW = 0.2  # a positive scored under this is probably mislabelled
DROP_NEAR_ABOVE = 0.8  # a near-miss scored over this is probably answered after all
KEEP_PERCENT = 90  # of the answerable questions the dense gate lets through
KINDS = {"ans": "answerable", "near": "near_miss", "oos": "out_of_scope"}


def _prob(logit: float) -> float:
    return 1 / (1 + math.exp(-logit))


@dataclass(frozen=True)
class Cleaned:
    pairs: list[dict]  # without the questions the scores contradict
    retr: list[dict]  # without the near-misses that look answered: the answerables stay, see below
    mislabelled: frozenset[str]  # answerable questions dropped from the pairs
    answered: frozenset[str]  # near-miss questions dropped


def clean(pairs: list[dict], retr: list[dict], oof: Oof) -> Cleaned:
    """Drops the labels the out-of-fold scores contradict.

    A dropped answerable question stays in retr: it is still a question the gate should pass, so
    the rates count it, and only the threshold ignores it (see freeze_min_logit).
    """
    bad_ans = {p["q"] for p, s in zip(pairs, oof.pairs, strict=True)
               if p["kind"] == "pos" and _prob(s) < DROP_POS_BELOW}  # fmt: skip
    bad_near = {r["q"] for r, s in zip(retr, oof.retr, strict=True)
                if r["kind"] == "near" and _prob(max(s)) > DROP_NEAR_ABOVE}  # fmt: skip
    return Cleaned(
        [p for p in pairs if p["q"] not in bad_ans | bad_near],
        [r for r in retr if r["q"] not in bad_near],
        frozenset(bad_ans),
        frozenset(bad_near),
    )


def _best(scores: list[float]) -> float:
    return max(scores[:GATE_SPANS])


def freeze_min_logit(
    retr: list[dict], oof: Oof, min_score: float, ignore: frozenset[str] = frozenset()
) -> float:
    """The logit that keeps KEEP_PERCENT of the answerable questions the dense gate lets through.

    ignore holds the questions cleaning found mislabelled: they would drag the threshold down.
    """
    best = sorted(
        _best(s) for r, s in zip(retr, oof.retr, strict=True)
        if r["kind"] == "ans" and r["dense"][0] >= min_score and r["q"] not in ignore
    )  # fmt: skip
    if not best:
        raise ValueError("no answerable question passes min_score: nothing to calibrate on")
    # rounded down to the 4 places the config shows, so the printed value keeps the same questions
    return math.floor(best[len(best) * (100 - KEEP_PERCENT) // 100] * 1e4) / 1e4


def found_rates(retr: list[dict], oof: Oof, min_score: float, min_logit: float) -> dict[str, float]:
    """Share of each kind of question that would be found, from out-of-fold scores.

    Answerable counts every generated answerable question, the mislabelled ones too.
    """
    out = {}
    for kind, name in KINDS.items():
        rows = [(r, s) for r, s in zip(retr, oof.retr, strict=True) if r["kind"] == kind]
        found = sum(r["dense"][0] >= min_score and _best(s) >= min_logit for r, s in rows)
        out[name] = round(found / len(rows), 3) if rows else float("nan")
    return out

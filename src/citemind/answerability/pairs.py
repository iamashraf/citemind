"""Training pairs from generated questions, filtered as the measured run filtered them.

A pair is {doc, q, span, label, kind}. A retrieval row is {q, kind, doc, gold, top, dense}: the
three nearest spans by dense similarity, which is what the provider would hand the gate.
"""

import re

import numpy as np

from citemind.answerability.questions import span_id
from citemind.provider.spans import Span

TOP = 3
FORMAT_CHARS = (12, 220)
OWN_RANK = 2  # a question's own section must rank in the document's top two
MIN_OWN_SIM = 0.45
COVERED = 0.75  # share of a question's content words found in one top section: it answers it
COVERED_WITH_NUMBERS = 0.5  # ... or this share when every number in the question is there too
NEAR_REPEAT = 0.93  # two near-miss questions this close are one
STOP = frozenset(
    "what which would about does with from have this that your when where there their they will "  # noqa: SIM905
    "could should much many than then also into over only other these those been being were here "
    "some such how can the and for you are not any".split()
)
HEADING_COPY = 0.8  # word overlap with the heading above which a question just copies it
NEAR_OF_ANS = 0.86  # a near-miss or off-topic question this close to an answerable one is dropped
NEAR_OF_OWN_DOC = 0.90
SIBLING_MARGIN = 0.03  # the nearest sibling is a hard negative only when clearly worse


def unit(vectors: list[list[float]] | np.ndarray) -> np.ndarray:
    a = np.asarray(vectors, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def clean_questions(raw: list[dict]) -> list[dict]:
    """One-line questions of a sane length, ending in '?', without repeats."""
    seen: set[str] = set()
    out = []
    for row in raw:
        q = re.sub(r"\s+", " ", row["q"]).strip()
        if not FORMAT_CHARS[0] <= len(q) <= FORMAT_CHARS[1] or not q.endswith("?"):
            continue
        if q.lower() not in seen:
            seen.add(q.lower())
            out.append({**row, "q": q})
    return out


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9£%.]+", text.lower()))


def _content_words(question: str) -> list[str]:
    words = re.findall(r"[a-z0-9£%.]+", question.lower().replace(",", ""))
    return [
        w
        for w in words
        if w.strip(".") and w not in STOP and (len(w) >= 4 or any(c.isdigit() for c in w))
    ]


def _answered_by_text(question: str, sections: list[Span]) -> bool:
    """True when a near-miss question's own words are already in one of the nearest sections."""
    words = _content_words(question)
    numbers = [w for w in words if any(c.isdigit() for c in w)]
    for s in sections:
        text = s.text.lower().replace(",", "")
        share = sum(w in text for w in words) / max(len(words), 1)
        if share >= COVERED or (
            numbers and all(w in text for w in numbers) and share >= COVERED_WITH_NUMBERS
        ):
            return True
    return False


def _plausible(
    row: dict,
    sims: np.ndarray,
    own: int | None,
    docs: list[int],
    spans: list[Span],
    min_score: float,
) -> bool:
    """False for a question whose label the dense scores or the section text contradict."""
    if row["kind"] == "oos":  # one that passes the dense gate may well be answerable
        return float(sims.max()) < min_score
    if row["kind"] == "near":
        nearest = sorted(docs, key=lambda j: -sims[j])[:TOP]
        return not _answered_by_text(row["q"], [spans[j] for j in nearest])
    if row["kind"] != "ans":
        return True
    if own is None:
        return False
    span = spans[own]
    rank = sorted(docs, key=lambda j: -sims[j]).index(own)
    heading = _words(span.heading_path[-1]) if span.heading_path else set()
    words = _words(row["q"])
    copies = bool(heading) and len(heading & words) / len(heading | words) > HEADING_COPY
    return rank < OWN_RANK and not copies and bool(sims[own] >= MIN_OWN_SIM)


def _drop_repeats(rows: list[dict], keep: list[int], vectors: np.ndarray) -> list[int]:
    """The first of any near-miss questions that are nearly the same question."""
    out: list[int] = []
    for i in keep:
        near = rows[i]["kind"] == "near"
        if not (
            near
            and any(vectors[i] @ vectors[j] > NEAR_REPEAT for j in out if rows[j]["kind"] == "near")
        ):
            out.append(i)
    return out


def _drop_near_duplicates(rows: list[dict], keep: list[int], vectors: np.ndarray) -> list[int]:
    """A near-miss or off-topic question that nearly repeats an answerable one is answered."""
    ans = [i for i in keep if rows[i]["kind"] == "ans"]
    if not ans:
        return keep
    close = vectors @ vectors[ans].T
    ans_docs = np.array([rows[i]["doc"] for i in ans])
    out: list[int] = []
    for i in keep:
        r = rows[i]
        if r["kind"] != "ans":
            same_doc = close[i][ans_docs == r["doc"]]
            if (close[i] > NEAR_OF_ANS).any() or (
                r["kind"] == "near" and (same_doc > NEAR_OF_OWN_DOC).any()
            ):
                continue
        out.append(i)
    return out


def _pairs_for(row: dict, sims: np.ndarray, ids: list[str], docs: list[int], rng) -> list[dict]:
    """Label 1 for the section a question was written from; 0 for the sections it is not about."""

    def pair(j: int, label: int, kind: str) -> dict:
        return {"doc": row["doc"], "q": row["q"], "span": ids[j], "label": label, "kind": kind}

    if row["kind"] == "oos":
        return [pair(int(j), 0, "oos") for j in np.argsort(-sims)[:2]]
    ranked = sorted(docs, key=lambda j: -sims[j])
    if row["kind"] == "near":
        return [pair(ranked[0], 0, "nm")] + (
            [pair(int(rng.choice(ranked[1:])), 0, "nm")] if len(ranked) > 1 else []
        )
    own = ids.index(row["span"])
    sib = [j for j in ranked if j != own]
    clear = bool(sib) and sims[own] - sims[sib[0]] >= SIBLING_MARGIN  # else it may answer too
    out = [pair(own, 1, "pos")] + ([pair(sib[0], 0, "hardneg")] if clear else [])
    rest = sib[1:] if clear else sib
    return out + ([pair(int(rng.choice(rest)), 0, "hardneg")] if rest else [])


def build_pairs(
    rows: list[dict], vectors: np.ndarray, spans: list[Span], span_vectors: np.ndarray,
    min_score: float, rng: np.random.Generator,
) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """Pairs and retrieval rows. vectors and span_vectors are unit rows, one per row and span."""
    ids = [span_id(s) for s in spans]
    in_doc: dict[str, list[int]] = {}
    for j, s in enumerate(spans):
        in_doc.setdefault(s.doc_id, []).append(j)
    sims = vectors @ span_vectors.T
    keep = []
    for i, r in enumerate(rows):
        own = ids.index(r["span"]) if r["span"] in ids else None
        if _plausible(r, sims[i], own, in_doc.get(r["doc"], []), spans, min_score):
            keep.append(i)
    pairs: list[dict] = []
    retr: list[dict] = []
    for i in _drop_near_duplicates(rows, _drop_repeats(rows, keep, vectors), vectors):
        r = rows[i]
        order = np.argsort(-sims[i])[:TOP]
        top = [ids[j] for j in order]
        dense = [float(sims[i, j]) for j in order]
        retr.append({"q": r["q"], "kind": r["kind"], "doc": r["doc"], "gold": r["span"],
                     "top": top, "dense": dense})  # fmt: skip
        pairs += _pairs_for(r, sims[i], ids, in_doc[r["doc"]], rng)
    return pairs, retr

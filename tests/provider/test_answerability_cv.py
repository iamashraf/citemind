"""The build's logic on tiny fakes: pairs, folds, cleaning and the frozen threshold."""

import numpy as np
import pytest

from citemind.answerability import calibrate, cv, pairs
from citemind.answerability.cv import Oof
from citemind.provider.spans import Span

LABELS = frozenset({"public"})


def span(doc, n, heading, text="body"):
    return Span(doc, n, doc.title(), (doc.title(), heading), text, LABELS, "2026-01-01", None)


SPANS = [span("cards", 0, "Fees"), span("cards", 1, "Limits"), span("cards", 2, "Closing"),
         span("loans", 0, "Rates")]  # fmt: skip
EYE = np.eye(4, dtype=np.float32)  # span j is axis j


def vec(**axes):
    v = np.array([axes.get(f"a{j}", 0.0) for j in range(4)], dtype=np.float32)
    return v / np.linalg.norm(v)


def row(kind, q, doc="cards", span_id=None):
    return {"kind": kind, "doc": doc, "q": q, "span": span_id}


def make(rows, vectors, min_score=0.7):
    return pairs.build_pairs(
        rows, np.stack(vectors), SPANS, EYE, min_score, np.random.default_rng(1)
    )


def test_clean_questions_keeps_one_line_questions_without_repeats():
    raw = [{"q": q} for q in ["How  do I\nopen it?", "how do i open it?", "No mark here", "Why?",
                              "x" * 230 + "?", "What is the late fee?"]]  # fmt: skip
    assert [r["q"] for r in pairs.clean_questions(raw)] == [
        "How do I open it?",
        "What is the late fee?",
    ]


def test_an_answerable_question_gets_its_section_and_two_siblings_as_negatives():
    got, retr = make([row("ans", "q1?", span_id="cards#s0")], [vec(a0=1, a1=0.5, a2=0.2)])
    assert [(p["span"], p["label"], p["kind"]) for p in got] == [
        ("cards#s0", 1, "pos"), ("cards#s1", 0, "hardneg"), ("cards#s2", 0, "hardneg")]  # fmt: skip
    assert retr[0]["top"][0] == "cards#s0" and retr[0]["gold"] == "cards#s0"


def test_a_sibling_nearly_as_close_as_the_answer_is_not_the_hard_negative():
    got, _ = make([row("ans", "q1?", span_id="cards#s0")], [vec(a0=1, a1=0.99, a2=0.1)])
    negatives = [p["span"] for p in got if p["label"] == 0]
    assert len(negatives) == 1  # only the random sibling; the close one may answer it too


@pytest.mark.parametrize(
    "v",
    [
        vec(a0=1, a1=1.1, a2=1.05),  # its own section is only third in its document
        vec(a0=1, a3=3),  # first in its document but too far from it (0.32 < 0.45)
    ],
)
def test_dense_scores_that_contradict_an_answerable_label_drop_it(v):
    got, retr = make([row("ans", "q1?", span_id="cards#s0")], [v])
    assert got == [] and retr == []


def test_a_question_that_copies_its_heading_is_dropped():
    got, _ = make([row("ans", "Fees", span_id="cards#s0")], [vec(a0=1)])
    assert got == []


def test_an_off_topic_question_that_passes_the_dense_gate_is_dropped():
    rows = [row("oos", "close?", doc="loans"), row("oos", "far?", doc="loans")]
    got, retr = make(rows, [vec(a3=1), vec(a0=1, a1=1, a2=1, a3=0.4)])
    assert [r["q"] for r in retr] == ["far?"]
    assert [(p["label"], p["kind"]) for p in got] == [(0, "oos"), (0, "oos")]


def test_a_near_miss_gets_two_negatives_and_one_that_repeats_an_answer_is_dropped():
    rows = [row("ans", "How much is it?", span_id="cards#s0"), row("near", "How much is it?!"),
            row("near", "Something else?")]  # fmt: skip
    same = vec(a0=1, a1=0.2)
    got, retr = make(rows, [same, same, vec(a1=1, a0=0.3)])
    assert [r["q"] for r in retr] == ["How much is it?", "Something else?"]
    assert [p["kind"] for p in got if p["q"] == "Something else?"] == ["nm", "nm"]


SECTIONS = [span("cards", 0, "Fees", "The annual fee is 25 pounds, billed in January."),
            span("cards", 1, "Limits", "Your credit limit starts at 500 pounds.")]  # fmt: skip


def test_a_near_miss_whose_words_are_already_in_a_nearby_section_is_answered():
    assert pairs._answered_by_text("Is the annual fee billed in January?", SECTIONS)
    assert pairs._answered_by_text("Can I pay 25 pounds in March?", SECTIONS)  # its number is there
    assert not pairs._answered_by_text("Is there a monthly charge for overseas travel?", SECTIONS)


def test_a_near_miss_that_nearly_repeats_an_earlier_one_is_dropped():
    asks = ["How much is the foreign fee?", "How much is the foreign fee??", "Is another free?"]
    rows = [row("near", q) for q in asks]
    same = vec(a1=1, a0=0.2)
    _, retr = make(rows, [same, same, vec(a2=1, a0=0.2)])
    assert [r["q"] for r in retr] == ["How much is the foreign fee?", "Is another free?"]


class FakeModel:
    def __init__(self, fitted_on):
        self.fitted_on = fitted_on

    def predict(self, items):
        return [float(len(q)) for q, _ in items]

    def save(self, path):
        path.mkdir(exist_ok=True)


class FakeTrainer:
    def __init__(self):
        self.fits: list[set[str]] = []
        self.span_docs: list[set[str]] = []

    def fit(self, data):
        self.fits.append({p["doc"] for p in data})
        self.span_docs.append({cv.span_doc(p["span"]) for p in data})
        return FakeModel(self.fits[-1])


def test_folds_hold_whole_documents_and_need_enough_of_them():
    fold = cv.fold_of({f"d{i}" for i in range(10)}, 5)
    assert sorted(fold.values()) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    with pytest.raises(ValueError, match="cannot fill"):
        cv.fold_of({"a", "b"}, 5)


def test_a_document_is_scored_only_by_a_model_that_never_trained_on_it():
    docs = [f"d{i}" for i in range(4)]
    data = [{"doc": d, "q": f"q{d}?", "span": f"{d}#s0", "label": 1, "kind": "pos"} for d in docs]
    retr = [{"doc": d, "q": f"q{d}?", "top": [f"{d}#s0", "x#s0", "y#s0"]} for d in docs]
    trainer = FakeTrainer()
    oof = cv.cross_validate(data, retr, trainer, folds=2)
    assert len(trainer.fits) == 2
    assert trainer.fits[0].isdisjoint(trainer.fits[1])  # each fold trains on the other half
    assert len(oof.pairs) == 4 and all(len(s) == 3 for s in oof.retr)
    assert oof.pairs == [float(len(p["q"])) for p in data]  # every pair scored, in order


def test_a_span_of_a_held_out_document_never_enters_a_folds_training():
    docs = [f"d{i}" for i in range(6)]
    fold = cv.fold_of(set(docs), 3)
    # each question's two negatives are spans of other documents, as for off-topic questions
    data = [
        {"doc": d, "q": f"q{d}?", "span": f"{o}#s0", "label": 0, "kind": "oos"}
        for d in docs for o in docs if o != d
    ]  # fmt: skip
    retr = [
        {"doc": d, "q": f"q{d}?", "top": [f"{docs[(i + 1) % 6]}#s0"]} for i, d in enumerate(docs)
    ]
    trainer = FakeTrainer()
    oof = cv.cross_validate(data, retr, trainer, folds=3)
    for f in range(3):
        held = {d for d in docs if fold[d] == f}
        assert trainer.fits[f].isdisjoint(held) and trainer.span_docs[f].isdisjoint(held)
    # the mix is recorded: a top span counts as held out only in its own document's fold
    for i, d in enumerate(docs):
        assert oof.held[i] == [fold[docs[(i + 1) % 6]] == fold[d]]


def logit(p):
    return float(np.log(p / (1 - p)))


def test_clean_drops_positives_scored_low_and_near_misses_scored_high_by_other_folds():
    pos, neg = {"kind": "pos"}, {"kind": "hardneg"}
    data = [{**pos, "q": "a?"}, {**neg, "q": "a?"}, {**pos, "q": "b?"}]
    data += [{"kind": "nm", "q": "n1?"}, {"kind": "nm", "q": "n2?"}]
    kinds = [("ans", "a?"), ("ans", "b?"), ("near", "n1?"), ("near", "n2?"), ("oos", "o?")]
    retr = [{"kind": k, "q": q} for k, q in kinds]
    oof = Oof(
        [logit(0.1), logit(0.9), logit(0.25), -1.0, -1.0],
        [[0, 0, 0], [0, 0, 0], [logit(0.85), 0, 0], [logit(0.7), 0, 0], [5, 5, 5]],
    )
    cleaned = calibrate.clean(data, retr, oof)
    assert cleaned.mislabelled == {"a?"} and cleaned.answered == {"n1?"}  # p=.1 < .2, .85 > .8
    assert {p["q"] for p in cleaned.pairs} == {"b?", "n2?"}
    # a dropped answerable question stays in retr: the rates still count it
    assert {r["q"] for r in cleaned.retr} == {"a?", "b?", "n2?", "o?"}


def gated(dense, kind="ans"):
    return {"q": "q", "kind": kind, "dense": [dense, 0.0, 0.0]}


def test_min_logit_keeps_ninety_percent_of_dense_gated_answerables_rounded_down():
    retr = [gated(0.9) for _ in range(20)] + [gated(0.1), gated(0.9, "near")]  # last two: ignored
    best = [i + 0.123456 for i in range(20)]  # best of the top two spans
    oof = Oof([], [[b, b - 5, 99.0] for b in best] + [[-50, 0, 0], [-50, 0, 0]])  # third is unseen
    t = calibrate.freeze_min_logit(retr, oof, min_score=0.65)
    assert t == 2.1234  # the 3rd lowest, floored to 4 places: 18 of 20 keep (90%)
    assert sum(b >= t for b in best) == 18


def test_min_logit_ignores_questions_cleaning_found_mislabelled():
    retr = [{**gated(0.9), "q": f"q{i}"} for i in range(10)]
    oof = Oof([], [[float(i), 0, 0] for i in range(10)])
    assert calibrate.freeze_min_logit(retr, oof, 0.65) == 1.0
    assert calibrate.freeze_min_logit(retr, oof, 0.65, frozenset({"q0", "q1"})) == 2.0


def test_min_logit_needs_answerables_behind_the_dense_gate():
    with pytest.raises(ValueError, match="nothing to calibrate"):
        calibrate.freeze_min_logit([gated(0.1)], Oof([], [[0, 0, 0]]), 0.65)


def test_found_rates_apply_the_dense_gate_first_then_the_logit():
    retr = [gated(0.9), gated(0.9), gated(0.1), gated(0.9, "near"), gated(0.9, "oos")]
    oof = Oof([], [[3, 0, 0], [-3, -3, 0], [9, 0, 0], [3, 0, 0], [-9, -9, 0]])
    rates = calibrate.found_rates(retr, oof, 0.65, 0.0)
    assert rates == {"answerable": 0.333, "near_miss": 1.0, "out_of_scope": 0.0}

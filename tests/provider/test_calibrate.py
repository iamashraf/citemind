import json

import pytest

from citemind.provider.calibrate import Question, load_questions, measure, report, thresholds
from citemind.provider.snapshot import build_snapshot


def test_loader_refuses_heldout(tmp_path):
    path = tmp_path / "answers_heldout.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="tune set only"):
        load_questions(path)


def test_loader_refuses_non_tune_rows(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"split": "heldout"}) + "\n")
    with pytest.raises(ValueError, match="not split=tune"):
        load_questions(path)


def test_thresholds_keep_ninety_percent():
    qs = [Question("basic", s / 100, True, True) for s in range(1, 21)]
    qs.append(Question("near_miss", 0.99, False, False))
    low_gate, p75 = thresholds(qs)
    assert low_gate == 0.03  # two of twenty answerable fall below
    assert p75 == pytest.approx(0.1525)
    assert "false-found" in report(qs, low_gate, p75)


def test_no_answerable_is_an_error():
    with pytest.raises(ValueError, match="no answerable"):
        thresholds([Question("near_miss", 0.5, False, False)])


def test_measure_marks_answerable_and_false_found(write_docs, doc, embedder):
    folder = write_docs(
        {
            "a.md": doc(title="Fees", body="late fee twelve pounds"),
            "b.md": doc(title="Cats", body="cats purr"),
        }
    )
    rows = [
        {"kind": "basic", "question": "late fee", "must_contain": ["twelve pounds"]},
        {"kind": "out_of_scope", "question": "late fee", "must_contain": []},
        {"kind": "basic", "question": "late fee", "must_contain": ["absent text"]},
    ]
    got = measure(rows, build_snapshot(folder, embedder), embedder)
    assert [(q.answerable, q.hit_at_k) for q in got] == [
        (True, True),
        (False, False),
        (False, False),
    ]
    assert got[1].top_score > 0

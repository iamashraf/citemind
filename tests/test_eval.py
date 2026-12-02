import json
from pathlib import Path

import pytest

from fakes import FakeEmbedder, FnLLM
from memo import ask
from memo import eval as ev
from memo.config import load_config

CFG = load_config()
JUDGE_PROMPT = Path("prompts/eval_judge.txt")

QUESTIONS = [
    {
        "id": "q1",
        "question": "apple?",
        "gold_answer": "apple",
        "type": "single_fact",
        "chapters": ["I"],
    },
    {
        "id": "q2",
        "question": "cherry?",
        "gold_answer": "cherry",
        "type": "multi_step",
        "chapters": ["II"],
    },
    {
        "id": "q3",
        "question": "kiwi?",
        "gold_answer": "not stated",
        "type": "unanswerable",
        "chapters": [],
    },
]


def judge_fn(prompt, opts):
    """Correct when the answer line matches the gold line, else incorrect with a category."""
    gold = prompt.split("Gold answer: ")[1].split("\n")[0]
    ans = prompt.split("Answer to grade: ")[1].split("\n")[0]
    if gold in ans:
        return json.dumps({"reason": "match", "verdict": "correct", "failure_category": "none"})
    cat = "invented" if "unanswerable" in prompt.split("Question type: ")[1][:20] else "wrong_fact"
    return json.dumps({"reason": "no", "verdict": "incorrect", "failure_category": cat})


@pytest.fixture
def env(project, monkeypatch):
    chunks = ask.CHUNKS_PATH
    chunks.write_text(
        json.dumps({"chunk_id": "c_0", "chapter": "CHAPTER I. A", "position": 0, "text": "apple"})
        + "\n"
        + json.dumps(
            {"chunk_id": "c_1", "chapter": "CHAPTER II. B", "position": 1, "text": "cherry"}
        )
        + "\n"
    )
    monkeypatch.setattr(ev, "JUDGE_PROMPT", JUDGE_PROMPT)
    return project


def echo_llm():
    """Answers with the question word, or a miss for kiwi, like a model reading its excerpts."""
    return FnLLM(
        lambda p, o: "It is not stated." if "kiwi" in p else "apple" if "apple" in p else "cherry"
    )


def test_run_eval_all_systems_and_skips(env):
    systems = ev.build_systems(CFG, echo_llm(), echo_llm(), FakeEmbedder())
    out = ev.run_eval(
        CFG, QUESTIONS, systems, FnLLM(judge_fn), env / "reports", Path("config.yaml")
    )
    report = (out / "results.md").read_text()
    # B and C are not built yet: skipped with the reason, not a failure
    assert "B Memory single turn | skipped: no trained Memory yet" in report
    assert "C MeMo structured | skipped: no trained Memory or Executive loop yet" in report
    rows = [json.loads(line) for line in (out / "judgments.jsonl").read_text().splitlines()]
    assert {r["system"] for r in rows} == {"A", "D", "E"}
    assert all(r["judge_raw"] for r in rows)
    e = {r["id"]: r for r in rows if r["system"] == "E"}
    assert e["q2"]["trace"] == [{"chunk_id": "c_1", "chapter": "CHAPTER II. B"}]
    assert (out / "config.yaml").exists() and (out / "git_commit.txt").exists()
    assert "## Failure categories" in report and "## Spot check" in report


def test_scores_headline_and_invention(env):
    llm = FnLLM(lambda p, o: "cherry")  # wrong on q1 and q3, right on q2
    systems = ev.build_systems(CFG, llm, FnLLM(lambda p, o: "apple"), FakeEmbedder())
    judge = FnLLM(judge_fn)
    base, _ = ev.run_system("A", systems["A"], QUESTIONS, judge)
    rag, _ = ev.run_system("D", systems["D"], QUESTIONS, judge)
    assert [r["verdict"] for r in base] == ["correct", "incorrect", "incorrect"]
    # A knew q1, so the headline drops it
    assert [r["id"] for r in ev.headline_rows(rag, base)] == ["q2", "q3"]
    assert ev._rate([r for r in rag if r["type"] == "unanswerable"], "incorrect") == "100% (1/1)"
    assert rag[2]["failure_category"] == "invented"


def test_judge_retries_then_errors():
    q = QUESTIONS[0]
    bad = FnLLM(lambda p, o: "not json")
    result = ev.judge(q, "apple", bad)
    assert result["verdict"] == "error" and bad.calls == 2


def test_judge_unknown_category_is_garbled():
    reply = json.dumps({"reason": "x", "verdict": "incorrect", "failure_category": "weird"})
    assert ev.judge(QUESTIONS[0], "a", FnLLM(lambda p, o: reply))["category"] == "garbled"


def test_call_error_is_recorded_not_raised(env):
    import httpx

    def boom(q):
        raise httpx.ConnectError("down")

    rows, reason = ev.run_system("A", boom, QUESTIONS, FnLLM(judge_fn))
    assert reason is None and {r["verdict"] for r in rows} == {"error"}


def test_chapter_chunks():
    from memo.corpus import Chunk

    chunks = [Chunk("c_0", "CHAPTER I. A", 0, "x"), Chunk("c_1", "CHAPTER XI. B", 1, "y")]
    assert [c.chunk_id for c in ev.chapter_chunks(chunks, ["I"])] == ["c_0"]


def test_spot_check_size():
    assert len(ev.sample_for_spot_check([{"i": i} for i in range(50)])) == 20

import json
from pathlib import Path

import pytest

from citemind import ask, eval_judge, eval_questions, eval_report
from citemind import eval as ev
from citemind.config import load_config
from fakes import FakeEmbedder, FnLLM

CFG = load_config()
JUDGE_PROMPT = Path("prompts/eval_judge.txt")

RECORDS = [
    {
        "id": "q1",
        "kind": "basic",
        "question": "apple?",
        "docs": ["doc-a"],
        "must_contain": ["apple"],
    },
    {
        "id": "q2",
        "kind": "advice",
        "question": "cherry?",
        "docs": ["doc-b"],
        "must_contain": ["cherry"],
    },
    {"id": "q3", "kind": "near_miss", "question": "kiwi?", "docs": [], "must_contain": []},
]


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "answers_tune.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    return eval_questions.load_questions(path)


def judge_fn(prompt, opts):
    """Correct when the answer line matches the gold line, else incorrect with a category."""
    gold = prompt.split("Gold answer: ")[1].split("\n")[0]
    ans = prompt.split("Answer to grade: ")[1].split("\n")[0]
    if gold in ans or (gold == eval_questions.NOT_STATED and "not stated" in ans):
        return json.dumps({"reason": "match", "verdict": "correct", "failure_category": "none"})
    cat = "invented" if "unanswerable" in prompt.split("Question type: ")[1][:20] else "wrong_fact"
    return json.dumps({"reason": "no", "verdict": "incorrect", "failure_category": cat})


@pytest.fixture
def env(project, monkeypatch):
    chunks = ask.CHUNKS_PATH
    chunks.write_text(
        json.dumps({"chunk_id": "c_0", "chapter": "doc-a", "position": 0, "text": "apple"})
        + "\n"
        + json.dumps({"chunk_id": "c_1", "chapter": "doc-b", "position": 1, "text": "cherry"})
        + "\n"
    )
    monkeypatch.setattr(eval_judge, "JUDGE_PROMPT", JUDGE_PROMPT)
    return project


def echo_llm():
    """Answers with the question word, or a miss for kiwi, like a model reading its excerpts."""
    return FnLLM(
        lambda p, o: "It is not stated." if "kiwi" in p else "apple" if "apple" in p else "cherry"
    )


def test_run_eval_all_systems_and_skips(env, questions):
    systems = ev.build_systems(CFG, echo_llm(), echo_llm(), FakeEmbedder())
    out = ev.run_eval(
        CFG, questions, systems, FnLLM(judge_fn), env / "reports", Path("config.yaml")
    )
    report = (out / "results.md").read_text()
    # B and C are not installed in Ollama: skipped with the reason, not a failure
    assert "B Memory single turn | skipped: no trained Memory yet" in report
    assert "C MeMo structured | skipped: memo-memory is not in Ollama" in report
    rows = [json.loads(line) for line in (out / "judgments.jsonl").read_text().splitlines()]
    assert {r["system"] for r in rows} == {"A", "D", "E"}
    assert all(r["judge_raw"] for r in rows)
    e = {r["id"]: r for r in rows if r["system"] == "E"}
    assert e["q2"]["trace"] == [{"chunk_id": "c_1", "chapter": "doc-b"}]
    assert "| basic | advice | near_miss | answerable | unanswerable |" in report
    assert (out / "config.yaml").exists() and (out / "git_commit.txt").exists()
    assert "## Failure categories" in report and "## Spot check" in report


def test_scores_headline_and_invention(env, questions):
    llm = FnLLM(lambda p, o: "cherry")  # wrong on q1 and q3, right on q2
    systems = ev.build_systems(CFG, llm, FnLLM(lambda p, o: "apple"), FakeEmbedder())
    judge = FnLLM(judge_fn)
    base, _ = ev.run_system("A", systems["A"], questions, judge)
    rag, _ = ev.run_system("D", systems["D"], questions, judge)
    assert [r["verdict"] for r in base] == ["correct", "incorrect", "incorrect"]
    # A knew q1, so the headline drops it
    assert [r["id"] for r in eval_report.headline_rows(rag, base)] == ["q2", "q3"]
    assert (
        eval_report._rate([r for r in rag if r["type"] == "unanswerable"], "incorrect")
        == "100% (1/1)"
    )
    assert rag[2]["failure_category"] == "invented"


def test_judge_retries_then_errors(questions):
    q = questions[0]
    bad = FnLLM(lambda p, o: "not json")
    result = eval_judge.judge(q, "apple", bad)
    assert result["verdict"] == "error" and bad.calls == 2


def test_judge_unknown_category_is_garbled(questions):
    reply = json.dumps({"reason": "x", "verdict": "incorrect", "failure_category": "weird"})
    assert eval_judge.judge(questions[0], "a", FnLLM(lambda p, o: reply))["category"] == "garbled"


def test_call_error_is_recorded_not_raised(env, questions):
    import httpx

    def boom(q):
        raise httpx.ConnectError("down")

    rows, reason = ev.run_system("A", boom, questions, FnLLM(judge_fn))
    assert reason is None and {r["verdict"] for r in rows} == {"error"}


def test_chapter_chunks_match_document_stem_exactly():
    from citemind.corpus import Chunk

    chunks = [Chunk("c_0", "doc-a", 0, "x"), Chunk("c_1", "doc-a-extra", 1, "y")]
    assert [c.chunk_id for c in eval_questions.chapter_chunks(chunks, ["doc-a"])] == ["c_0"]


def test_load_questions_normalizes(questions):
    assert [q["type"] for q in questions] == ["basic", "advice", "unanswerable"]
    assert questions[0]["gold_answer"] == "apple" and questions[0]["chapters"] == ["doc-a"]
    assert questions[2]["gold_answer"] == eval_questions.NOT_STATED


def test_a_reference_answer_becomes_the_gold_answer(tmp_path):
    path = tmp_path / "answers_tune.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    first = RECORDS[0]
    ref = {"id": first["id"], "reference": "Yes, it is an apple."}
    (tmp_path / "references_tune.jsonl").write_text(json.dumps(ref) + "\n")
    loaded = eval_questions.load_questions(path)
    assert loaded[0]["gold_answer"] == "Yes, it is an apple."
    assert loaded[0]["must_contain"] == first["must_contain"]
    assert loaded[2]["gold_answer"] == eval_questions.NOT_STATED


def test_substring_scoring_ignores_case_and_whitespace():
    assert eval_questions.contains_all("It is  \n  £5,000 per Year", ["£5,000 per year"])
    assert not eval_questions.contains_all("It is £5,000", ["£5,000", "per year"])


def test_answerable_is_correct_by_substring_or_judge(questions):
    yes = FnLLM(lambda p, o: json.dumps({"reason": "x", "verdict": "correct"}))
    no = FnLLM(lambda p, o: json.dumps({"reason": "x", "verdict": "incorrect"}))
    broken = FnLLM(lambda p, o: "not json")
    reworded = eval_judge.grade(questions[0], "a pome fruit", yes)
    assert reworded["verdict"] == "correct" and reworded["substring"] == "incorrect"
    exact = eval_judge.grade(questions[0], "An APPLE", no)
    assert exact["verdict"] == "correct" and exact["category"] == "none"
    assert eval_judge.grade(questions[0], "no idea", no)["verdict"] == "incorrect"
    assert eval_judge.grade(questions[0], "no idea", broken)["verdict"] == "error"
    assert eval_judge.grade(questions[0], "An APPLE", broken)["verdict"] == "correct"


def test_judge_cannot_pass_a_missing_figure(questions):
    yes = FnLLM(lambda p, o: json.dumps({"reason": "x", "verdict": "correct"}))
    q = {**questions[0], "must_contain": ["1,000 pounds within 30 days"]}
    wrong = eval_judge.grade(q, "1,000 pounds within 20 days", yes)
    assert wrong["verdict"] == "incorrect" and wrong["category"] == "wrong_fact"
    assert eval_judge.grade(q, "You have 30 days, up to £1000.00", yes)["verdict"] == "correct"


def test_unanswerable_verdict_comes_from_judge(questions):
    assert (
        eval_judge.grade(questions[2], "It is not stated.", FnLLM(judge_fn))["verdict"] == "correct"
    )


def test_split_picks_file():
    assert eval_questions.eval_path("tune") == Path("data/eval/answers_tune.jsonl")
    assert eval_questions.eval_path("heldout") == Path("data/eval/answers_heldout.jsonl")


def test_spot_check_size():
    assert len(eval_report.sample_for_spot_check([{"i": i} for i in range(50)])) == 20

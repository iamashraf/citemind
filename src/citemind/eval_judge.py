"""Judge an answer and grade it: substring check plus an LLM judge."""

import json
from pathlib import Path
from string import Template
from typing import Any

from citemind.eval_questions import contains_all
from citemind.generate.records import figures
from citemind.llm import LLMClient

JUDGE_PROMPT = Path("prompts/eval_judge.txt")
CATEGORIES = ["wrong_fact", "partial", "no_answer", "invented", "garbled"]


def judge(q: dict[str, Any], answer: str, judge_llm: LLMClient) -> dict[str, Any]:
    prompt = Template(JUDGE_PROMPT.read_text()).substitute(
        type=q["type"], question=q["question"], gold=q["gold_answer"], answer=answer or "(empty)"
    )
    raw = ""
    for _ in range(2):  # one retry on unparseable output
        raw = judge_llm.chat([{"role": "user", "content": prompt}], json_mode=True, temperature=0)
        try:
            parsed = json.loads(raw)
            verdict = parsed["verdict"]
            category = parsed.get("failure_category", "none")
        except ValueError, KeyError, TypeError, AttributeError:
            continue
        if verdict in ("correct", "incorrect"):
            if verdict == "correct":
                category = "none"
            elif category not in CATEGORIES:
                category = "garbled"
            return {
                "verdict": verdict,
                "category": category,
                "reason": str(parsed.get("reason", "")),
                "raw": raw,
            }
    return {"verdict": "error", "category": "none", "reason": "judge output unusable", "raw": raw}


def grade(q: dict[str, Any], answer: str, judge_llm: LLMClient) -> dict[str, Any]:
    """Answerable: correct by substring or by the judge, since a right answer may be reworded.
    Unanswerable: the judge decides. The substring result is kept as its own strict score."""
    judged = judge(q, answer, judge_llm)
    graded = {**judged, "judge_verdict": judged["verdict"], "substring": None}
    if q["type"] != "unanswerable":
        hit = contains_all(answer, q["must_contain"])
        graded["substring"] = "correct" if hit else "incorrect"
        if hit:
            graded |= {"verdict": "correct", "category": "none"}
        elif judged["verdict"] == "correct" and not (
            figures(" ".join(q["must_contain"])) <= figures(answer)
        ):
            graded |= {"verdict": "incorrect", "category": "wrong_fact"}
    return graded

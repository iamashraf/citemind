"""Score tables and the markdown report for one eval run."""

import json
import random
import statistics
from collections import Counter
from typing import Any

from citemind.config import Config
from citemind.eval_judge import CATEGORIES, JUDGE_PROMPT

SYSTEMS = {
    "A": "Base closed book",
    "B": "Memory single turn",
    "C": "MeMo structured",
    "D": "RAG baseline",
    "E": "Upper bound (correct documents pasted)",
}
KINDS = [
    "basic",
    "constrained",
    "advice",
    "conflicting",
    "regulated",
    "past_period",
    "near_miss",
    "out_of_scope",
]
SPOT_CHECK = 20


def _rate(rows: list[dict[str, Any]], verdict: str) -> str:
    graded = [r for r in rows if r["verdict"] != "error"]
    if not graded:
        return "n/a"
    hits = sum(r["verdict"] == verdict for r in graded)
    return f"{hits / len(graded):.0%} ({hits}/{len(graded)})"


def headline_rows(
    rows: list[dict[str, Any]], base_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Rows without the answerable questions that system A already got right."""
    known = {
        r["id"] for r in base_rows if r["verdict"] == "correct" and r["type"] != "unanswerable"
    }
    return [r for r in rows if r["id"] not in known]


def sample_for_spot_check(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return random.Random(0).sample(rows, min(SPOT_CHECK, len(rows)))


def _mean(rows: list[dict[str, Any]], key: str, digits: int) -> str:
    vals = [r[key] for r in rows if r["verdict"] != "error"]
    return str(round(statistics.mean(vals), digits or None)) if vals else "n/a"


def render_report(
    run_id: str,
    cfg: Config,
    results: dict[str, list[dict[str, Any]]],
    skipped: dict[str, str],
    n_questions: int,
) -> str:
    base = results.get("A", [])
    kinds = [k for k in KINDS if any(r["kind"] == k for rows in results.values() for r in rows)]
    cols = [*kinds, "answerable", "unanswerable"]
    pad = " |" * (len(cols) + 5)
    lines = [
        f"# Eval report {run_id}",
        "",
        f"- Questions: {n_questions}",
        f"- Judge: {cfg.eval.judge_backend} / {cfg.eval.judge_model}, prompt `{JUDGE_PROMPT}`",
        f"- Executive: {cfg.executive.backend} / {cfg.executive.model}",
        "- Accuracy is the share judged correct among graded answers. On unanswerable"
        " questions correct means it said the documents do not say.",
        "- An answerable question is correct if it holds every must_contain string or the judge"
        " says it states the same fact and no expected figure is missing. The Substring"
        " column is the strict match alone.",
        "- Headline leaves out answerable questions that system A got right.",
        "",
        "## Scores",
        "",
        "| System | Headline | All | "
        + " | ".join(cols)
        + " | Substring (answerable) | Invention | Latency ms | Calls |",
        "| --- | --- | --- | " + " | ".join("---" for _ in cols) + " | --- | --- | --- | --- |",
    ]
    for name, label in SYSTEMS.items():
        if name in skipped:
            lines.append(f"| {name} {label} | skipped: {skipped[name]} |{pad}")
            continue
        rows = results[name]
        head = rows if name == "A" else headline_rows(rows, base)
        ans = [r for r in rows if r["type"] != "unanswerable"]
        unans = [r for r in rows if r["type"] == "unanswerable"]
        per_col = [_rate([r for r in rows if r["kind"] == k], "correct") for k in kinds]
        per_col += [_rate(ans, "correct"), _rate(unans, "correct")]
        strict = _rate([{"verdict": r["substring"] or "error"} for r in ans], "correct")
        lines.append(
            f"| {name} {label} | {_rate(head, 'correct')} | {_rate(rows, 'correct')} | "
            + " | ".join(per_col)
            + f" | {strict} | {_rate(unans, 'incorrect')} | {_mean(rows, 'latency_ms', 0)}"
            + f" | {_mean(rows, 'model_calls', 1)} |"
        )
    errors = {n: sum(r["verdict"] == "error" for r in rows) for n, rows in results.items()}
    if any(errors.values()):
        bad = ", ".join(f"{n}={c}" for n, c in errors.items() if c)
        lines += ["", f"Ungraded (call or judge error): {bad}"]

    lines += [
        "",
        "## Failure categories",
        "",
        "| System | " + " | ".join(CATEGORIES) + " |",
        "| --- | " + " | ".join("---" for _ in CATEGORIES) + " |",
    ]
    for name, rows in results.items():
        tally = Counter(r["failure_category"] for r in rows if r["verdict"] == "incorrect")
        lines.append(f"| {name} | " + " | ".join(str(tally[c]) for c in CATEGORIES) + " |")

    lines += ["", "## System C failures", ""]
    if "C" in skipped:
        lines.append(f"System C skipped: {skipped['C']}")
    for r in (r for r in results.get("C", []) if r["verdict"] != "correct"):
        lines += [
            f"### {r['id']} ({r['type']}, {r['failure_category']})",
            "",
            f"- Question: {r['question']}",
            f"- Gold: {r['gold_answer']}",
            f"- Answer: {r['answer']}",
            f"- Judge: {r['judge_reason']}",
            "",
            "```json",
            json.dumps(r["trace"], indent=2),
            "```",
            "",
        ]

    lines += [
        "## Spot check",
        "",
        f"Read these {SPOT_CHECK} judgments in `judgments.jsonl` (raw judge output is in"
        " `judge_raw`) and note where you disagree.",
        "",
    ]
    all_rows = [r for rows in results.values() for r in rows]
    for r in sample_for_spot_check(all_rows):
        lines.append(f"- {r['system']} {r['id']}: {r['verdict']} ({r['failure_category']})")
    return "\n".join(lines) + "\n"

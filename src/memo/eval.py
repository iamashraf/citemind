"""Run the five systems over the eval questions, judge the answers and write the report."""

import json
import random
import re
import statistics
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Any

import httpx

from memo import ask
from memo.ask import Mode, ModeUnavailable
from memo.config import DEFAULT_PATH, Config
from memo.corpus import Chunk, read_chunks
from memo.llm import Embedder, LLMClient
from memo.models import load_memory_bases

QUESTIONS_PATH = Path("data/eval/questions.jsonl")
JUDGE_PROMPT = Path("prompts/eval_judge.txt")
REPORTS_DIR = Path("reports")
SYSTEMS = {
    "A": "Base closed book",
    "B": "Memory single turn",
    "C": "MeMo structured",
    "D": "RAG baseline",
    "E": "Upper bound (correct chapters pasted)",
}
TYPES = ["single_fact", "multi_step", "reverse_lookup", "unanswerable"]
CATEGORIES = ["wrong_fact", "partial", "no_answer", "invented", "garbled"]
SPOT_CHECK = 20

System = Callable[[dict[str, Any]], dict[str, Any]]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def chapter_chunks(chunks: list[Chunk], chapters: list[str]) -> list[Chunk]:
    """Chunks whose label 'CHAPTER II. TITLE' matches a numeral such as 'II'."""

    def numeral(label: str) -> str:
        m = re.match(r"CHAPTER ([IVXLCDM]+)", label)
        return m.group(1) if m else ""

    return [c for c in chunks if numeral(c.chapter) in chapters]


def _timed(fn: Callable[[], str]) -> tuple[str, int]:
    start = time.perf_counter()
    return fn(), round((time.perf_counter() - start) * 1000)


def build_systems(
    cfg: Config, llm: LLMClient, base_llm: LLMClient, embedder: Embedder | None
) -> dict[str, System]:
    """One callable per system. Each returns answer, trace, model_calls, latency_ms."""

    def base(q: dict[str, Any]) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": cfg.memory.system_prompt},
            {"role": "user", "content": q["question"]},
        ]
        text, ms = _timed(lambda: base_llm.chat(messages, temperature=0).strip())
        return {"answer": text, "trace": [], "model_calls": 1, "latency_ms": ms}

    def via_ask(mode: Mode) -> System:
        return lambda q: ask.answer(q["question"], mode, cfg, llm=llm, embedder=embedder)

    def upper(q: dict[str, Any]) -> dict[str, Any]:
        if not ask.CHUNKS_PATH.exists():
            raise ModeUnavailable("no chunks yet, run memo prep")
        picked = chapter_chunks(read_chunks(ask.CHUNKS_PATH), q["chapters"])
        excerpts = "\n\n".join(f"[{c.chapter}]\n{c.text}" for c in picked)
        messages = [
            {"role": "system", "content": ask.RAG_PROMPT.read_text()},
            {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {q['question']}"},
        ]
        text, ms = _timed(lambda: llm.chat(messages, temperature=0).strip())
        trace = [{"chunk_id": c.chunk_id, "chapter": c.chapter} for c in picked]
        return {"answer": text, "trace": trace, "model_calls": 1, "latency_ms": ms}

    return {
        "A": base,
        "B": via_ask(Mode.MEMORY),
        "C": via_ask(Mode.MEME),
        "D": via_ask(Mode.RAG),
        "E": upper,
    }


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


def run_system(
    name: str, system: System, questions: list[dict[str, Any]], judge_llm: LLMClient
) -> tuple[list[dict[str, Any]], str | None]:
    """Judgments for one system, or ([], reason) when the mode cannot run."""
    rows = []
    for q in questions:
        try:
            result = system(q)
            graded = judge(q, result["answer"], judge_llm)
        except ModeUnavailable as err:
            return [], err.reason
        except (httpx.HTTPError, ValueError) as err:  # one bad call must not lose the run
            result = {"answer": "", "trace": [], "model_calls": 0, "latency_ms": 0}
            graded = {"verdict": "error", "category": "none", "reason": str(err), "raw": ""}
        rows.append(
            {
                "system": name,
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "gold_answer": q["gold_answer"],
                "answer": result["answer"],
                "trace": result["trace"],
                "model_calls": result["model_calls"],
                "latency_ms": result["latency_ms"],
                "judge_raw": graded["raw"],
                "verdict": graded["verdict"],
                "failure_category": graded["category"],
                "judge_reason": graded["reason"],
            }
        )
    return rows, None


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
    pad = " |" * (len(TYPES) + 4)
    lines = [
        f"# Eval report {run_id}",
        "",
        f"- Questions: {n_questions}",
        f"- Judge: {cfg.eval.judge_backend} / {cfg.eval.judge_model}, prompt `{JUDGE_PROMPT}`",
        f"- Executive: {cfg.executive.backend} / {cfg.executive.model}",
        "- Accuracy is the share judged correct among graded answers. On unanswerable"
        " questions correct means it said the book does not say.",
        "- Headline leaves out answerable questions that system A got right.",
        "",
        "## Scores",
        "",
        "| System | Headline | All | " + " | ".join(TYPES) + " | Invention | Latency ms | Calls |",
        "| --- | --- | --- | " + " | ".join("---" for _ in TYPES) + " | --- | --- | --- |",
    ]
    for name, label in SYSTEMS.items():
        if name in skipped:
            lines.append(f"| {name} {label} | skipped: {skipped[name]} |{pad}")
            continue
        rows = results[name]
        head = rows if name == "A" else headline_rows(rows, base)
        per_type = [_rate([r for r in rows if r["type"] == t], "correct") for t in TYPES]
        unans = [r for r in rows if r["type"] == "unanswerable"]
        lines.append(
            f"| {name} {label} | {_rate(head, 'correct')} | {_rate(rows, 'correct')} | "
            + " | ".join(per_type)
            + f" | {_rate(unans, 'incorrect')} | {_mean(rows, 'latency_ms', 0)}"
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


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def run_eval(
    cfg: Config,
    questions: list[dict[str, Any]],
    systems: dict[str, System],
    judge_llm: LLMClient,
    reports_dir: Path = REPORTS_DIR,
    config_path: Path = DEFAULT_PATH,
) -> Path:
    run_id = "eval-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    results: dict[str, list[dict[str, Any]]] = {}
    skipped: dict[str, str] = {}
    for name in SYSTEMS:
        rows, reason = run_system(name, systems[name], questions, judge_llm)
        if reason:
            skipped[name] = reason
        else:
            results[name] = rows
    out = reports_dir / run_id
    out.mkdir(parents=True)
    (out / "judgments.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for rows in results.values() for r in rows)
    )
    (out / "results.md").write_text(render_report(run_id, cfg, results, skipped, len(questions)))
    (out / "config.yaml").write_text(config_path.read_text())
    (out / "git_commit.txt").write_text(_git_commit() + "\n")
    return out


def base_ollama_name(cfg: Config) -> str:
    for base in load_memory_bases():
        if base.hf_id == cfg.memory.base_model:
            return base.ollama_name
    raise ValueError(f"{cfg.memory.base_model} is not in models.yaml")

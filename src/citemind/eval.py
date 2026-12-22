"""Run the five systems over the eval questions, judge the answers and write the report."""

import json
import random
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

from citemind import ask
from citemind.ask import Mode, ModeUnavailable
from citemind.config import DEFAULT_PATH, Config
from citemind.corpus import Chunk, read_chunks
from citemind.generate.records import figures
from citemind.llm import Embedder, LLMClient
from citemind.models import load_memory_bases

EVAL_DIR = Path("data/eval")
JUDGE_PROMPT = Path("prompts/eval_judge.txt")
REPORTS_DIR = Path("reports")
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
NOT_STATED = "Not stated in the documents."
CATEGORIES = ["wrong_fact", "partial", "no_answer", "invented", "garbled"]
SPOT_CHECK = 20

System = Callable[[dict[str, Any]], dict[str, Any]]


def eval_path(split: str) -> Path:
    return EVAL_DIR / f"answers_{split}.jsonl"


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Synapse records plus the fields the systems and judge use: type, gold_answer, chapters.

    A references_<split>.jsonl file beside the questions gives the judge a full answer to compare
    with; must_contain stays the strict score."""
    refs_path = path.with_name(path.name.replace("answers_", "references_"))
    refs = {}
    if refs_path != path and refs_path.exists():
        rows = (json.loads(line) for line in refs_path.read_text().splitlines() if line)
        refs = {r["id"]: r["reference"] for r in rows}
    questions = []
    for line in path.read_text().splitlines():
        if line:
            q = json.loads(line)
            q["type"] = q["kind"] if q["must_contain"] else "unanswerable"
            q["gold_answer"] = refs.get(q["id"]) or "; ".join(q["must_contain"]) or NOT_STATED
            q["chapters"] = q["docs"]
            questions.append(q)
    return questions


def chapter_chunks(chunks: list[Chunk], chapters: list[str]) -> list[Chunk]:
    """Chunks of the given documents (Chunk.chapter is the document stem)."""
    return [c for c in chunks if c.chapter in chapters]


def contains_all(answer: str, must_contain: list[str]) -> bool:
    """Plain substring match after lowercasing and collapsing whitespace."""

    def norm(text: str) -> str:
        return " ".join(text.lower().split())

    return all(norm(m) in norm(answer) for m in must_contain)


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
            raise ModeUnavailable("no chunks yet, run citemind prep")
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


def run_system(
    name: str, system: System, questions: list[dict[str, Any]], judge_llm: LLMClient
) -> tuple[list[dict[str, Any]], str | None]:
    """Judgments for one system, or ([], reason) when the mode cannot run."""
    rows = []
    for q in questions:
        try:
            result = system(q)
            graded = grade(q, result["answer"], judge_llm)
        except ModeUnavailable as err:
            return [], err.reason
        except (httpx.HTTPError, ValueError) as err:  # one bad call must not lose the run
            result = {"answer": "", "trace": [], "model_calls": 0, "latency_ms": 0}
            graded = {
                "verdict": "error",
                "judge_verdict": "error",
                "substring": None,
                "category": "none",
                "reason": str(err),
                "raw": "",
            }
        rows.append(
            {
                "system": name,
                "id": q["id"],
                "type": q["type"],
                "kind": q["kind"],
                "question": q["question"],
                "gold_answer": q["gold_answer"],
                "answer": result["answer"],
                "trace": result["trace"],
                "model_calls": result["model_calls"],
                "latency_ms": result["latency_ms"],
                "judge_raw": graded["raw"],
                "verdict": graded["verdict"],
                "judge_verdict": graded["judge_verdict"],
                "substring": graded["substring"],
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

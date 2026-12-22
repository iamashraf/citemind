"""Run the five systems over the eval questions, judge the answers and write the report."""

import json
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from citemind import ask
from citemind.ask import Mode, ModeUnavailable
from citemind.config import DEFAULT_PATH, Config
from citemind.corpus import read_chunks
from citemind.eval_judge import grade
from citemind.eval_questions import chapter_chunks
from citemind.eval_report import SYSTEMS, render_report
from citemind.llm import Embedder, LLMClient
from citemind.models import load_memory_bases

REPORTS_DIR = Path("reports")

System = Callable[[dict[str, Any]], dict[str, Any]]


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

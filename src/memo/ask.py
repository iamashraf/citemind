"""Single entry point for answering a question. The CLI and the UI both call this."""

import json
import time
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from memo.config import Config
from memo.llm import Embedder, LLMClient, OllamaClient, make_client
from memo.models import list_ollama_models
from memo.rag import CHUNKS_PATH, INDEX_PATH, retrieve

RAG_PROMPT = Path("prompts/rag_answer.txt")
QA_PATH = Path("data/qa/final.jsonl")
RUNS_DIR = Path("runs")


class Mode(StrEnum):
    RAG = "rag"
    MEMORY = "memory"
    MEME = "meme"
    COMPARE = "compare"


class ModeUnavailable(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _unavailable(mode: Mode, cfg: Config | None = None) -> str | None:
    """Why a mode cannot run yet, or None when it can. Memory needs cfg to check Ollama."""
    if mode is Mode.RAG:
        return None if CHUNKS_PATH.exists() else "no chunks yet, run memo prep"
    if mode is Mode.MEMORY:
        if cfg is not None and _memory_installed(cfg):
            return None
        return "no trained Memory yet, run memo train and memo serve"
    if mode is Mode.MEME:
        return "no trained Memory or Executive loop yet"
    return "needs MeMo and RAG both working"


def available_modes(cfg: Config | None = None) -> dict[str, dict[str, Any]]:
    reasons = {mode: _unavailable(mode, cfg) for mode in Mode}
    return {m.value: {"enabled": r is None, "reason": r or ""} for m, r in reasons.items()}


def _answer_rag(
    question: str, cfg: Config, llm: LLMClient, embedder: Embedder
) -> tuple[str, list[dict[str, Any]]]:
    hits = retrieve(question, cfg.rag.top_k, embedder, CHUNKS_PATH, INDEX_PATH)
    excerpts = "\n\n".join(f"[{c.chapter}]\n{c.text}" for c, _ in hits)
    messages = [
        {"role": "system", "content": RAG_PROMPT.read_text()},
        {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"},
    ]
    trace = [
        {"chunk_id": c.chunk_id, "chapter": c.chapter, "score": round(s, 4), "text": c.text}
        for c, s in hits
    ]
    return llm.chat(messages, temperature=0).strip(), trace


def _answer_memory(question: str, cfg: Config, llm: LLMClient) -> str:
    messages = [
        {"role": "system", "content": cfg.memory.system_prompt},
        {"role": "user", "content": question},
    ]
    return llm.chat(messages, temperature=0).strip()


def answer(
    question: str,
    mode: Mode | str,
    cfg: Config,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    mode = Mode(mode)
    if reason := _unavailable(mode, cfg):
        raise ModeUnavailable(reason)
    if mode is Mode.MEMORY:
        llm = llm or OllamaClient(cfg.memory.ollama_name)
        start = time.perf_counter()
        text = _answer_memory(question, cfg, llm)
        return {
            "answer": text,
            "mode": mode.value,
            "trace": [{"question": question, "reply": text}],
            "model_calls": 1,
            "latency_ms": round((time.perf_counter() - start) * 1000),
        }
    if mode is not Mode.RAG:
        raise ModeUnavailable("not implemented yet")
    llm = llm or make_client(cfg.executive.backend, cfg.executive.model)
    embedder = embedder or OllamaClient(cfg.rag.embedding_model)
    start = time.perf_counter()
    text, trace = _answer_rag(question, cfg, llm, embedder)
    return {
        "answer": text,
        "mode": mode.value,
        "trace": trace,
        "model_calls": 1,
        "latency_ms": round((time.perf_counter() - start) * 1000),
    }


def _count_lines(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line) if path.exists() else 0


def _latest_run() -> dict[str, Any] | None:
    runs = sorted(RUNS_DIR.glob("*/metrics.json"))
    if not runs:
        return None
    return {"run": runs[-1].parent.name, "recall": json.loads(runs[-1].read_text()).get("recall")}


def _memory_installed(cfg: Config) -> bool:
    try:
        installed = list_ollama_models()
    except httpx.HTTPError:
        return False
    return any(name.split(":")[0] == cfg.memory.ollama_name for name in installed)


def status(cfg: Config) -> dict[str, Any]:
    return {
        "chunks": _count_lines(CHUNKS_PATH),
        "qa_pairs": _count_lines(QA_PATH),
        "latest_run": _latest_run(),
        "memory_in_ollama": _memory_installed(cfg),
    }

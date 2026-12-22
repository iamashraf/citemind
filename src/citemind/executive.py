"""The Executive: a plain loop that answers by interviewing the Memory in three stages."""

import json
import time
from pathlib import Path
from typing import Any

from citemind.config import Config
from citemind.llm import LLMClient

PROMPT_DIR = Path("prompts")
NO_ANSWER = "The Memory could not support an answer."
RETRY_NOTE = "That was not a valid JSON object. Reply with JSON only."


class _Run:
    def __init__(self, question: str, cfg: Config, executive: LLMClient, memory: LLMClient):
        self.question, self.cfg, self.executive, self.memory = question, cfg, executive, memory
        self.trace: list[dict[str, Any]] = []
        self.calls = 0
        self.follow_ups_left = cfg.executive.max_follow_ups

    def ask_memory(self, question: str, stage: str) -> str:
        """The one tool. Every call is a fresh single-turn request with the fixed system prompt."""
        messages = [
            {"role": "system", "content": self.cfg.memory.system_prompt},
            {"role": "user", "content": question},
        ]
        self.calls += 1
        reply = self.memory.chat(messages, temperature=0).strip()
        self.trace.append({"stage": stage, "question": question, "reply": reply})
        return reply

    def _exchange(self) -> str:
        lines = [f"Q: {t['question']}\nMemory: {t['reply']}" for t in self.trace if "reply" in t]
        return "\n\n".join(lines) or "(no questions asked yet)"

    def step(self, stage: str, prompt_file: str, extra: str = "") -> dict[str, Any] | None:
        """One Executive turn as a JSON object. A malformed reply gets one retry, then None."""
        system = (PROMPT_DIR / prompt_file).read_text()
        system = system.replace("{max_questions}", str(self.cfg.executive.max_sub_questions))
        user = f"User question: {self.question}\n\nExchange so far:\n{self._exchange()}\n\n{extra}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(2):
            self.calls += 1
            raw = self.executive.chat(messages, json_mode=True, temperature=0)
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict):
                return data
            self.trace.append({"stage": stage, "error": "malformed Executive reply", "raw": raw})
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": RETRY_NOTE},
            ]
        return None

    def follow_up(self, stage: str, data: dict[str, Any]) -> bool:
        """Run an `ask` request if the budget allows. False when there is nothing to run."""
        q = data.get("ask")
        if not isinstance(q, str) or not q.strip() or self.follow_ups_left <= 0:
            return False
        self.follow_ups_left -= 1
        self.ask_memory(q.strip(), stage)
        return True


def run_executive(
    question: str, cfg: Config, executive: LLMClient, memory: LLMClient
) -> dict[str, Any]:
    start = time.perf_counter()
    run = _Run(question, cfg, executive, memory)

    # Stage 1: grounding. Sub-questions beyond the budget are dropped and noted.
    cap = cfg.executive.max_sub_questions
    data = run.step("grounding", "exec_grounding.txt") or {}
    raw_subs = data.get("questions")
    subs = (
        [q.strip() for q in raw_subs if isinstance(q, str) and q.strip()]
        if isinstance(raw_subs, list)
        else []
    )
    if len(subs) > cap:
        run.trace.append({"stage": "grounding", "note": f"dropped {len(subs) - cap} over budget"})
    for q in subs[:cap]:
        run.ask_memory(q, "grounding")

    # Stage 2: entity identification, until one candidate remains or follow-ups run out.
    while run.follow_ups_left > 0:
        data = run.step("entity", "exec_entity.txt")
        if data is None or not run.follow_up("entity", data):
            break

    # Stage 3: answer seeking. When follow-ups run out the Executive must answer.
    final = None
    while final is None:
        spent = run.follow_ups_left <= 0
        extra = "No follow-up questions left. Give the final answer now." if spent else ""
        data = run.step("answer", "exec_answer.txt", extra)
        if data is None:
            break
        if isinstance(data.get("answer"), str) and data["answer"].strip():
            final = data["answer"].strip()
        elif spent or not run.follow_up("answer", data):
            break

    return {
        "answer": final or NO_ANSWER,
        "trace": run.trace,
        "model_calls": run.calls,
        "latency_ms": round((time.perf_counter() - start) * 1000),
    }

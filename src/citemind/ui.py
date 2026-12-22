"""Gradio demo page. Wiring only: every answer, status and model list comes from other modules."""

from dataclasses import replace
from typing import Any

import gradio as gr
import httpx

from citemind import ask, models
from citemind.config import Config


def _stats(result: dict[str, Any]) -> str:
    return f"{result['model_calls']} model calls, {result['latency_ms']} ms"


def _status_line(cfg: Config) -> str:
    s = ask.status(cfg)
    run = s["latest_run"]
    run_text = f"{run['run']} (recall {run['recall']})" if run else "none"
    memory = "yes" if s["memory_in_ollama"] else "no"
    memory += " (stale: corpus changed, retrain)" if s["memory_stale"] else ""
    return (
        f"**Chunks** {s['chunks']} | **QA pairs** {s['qa_pairs']} | "
        f"**Latest run** {run_text} | **{cfg.memory.ollama_name} in Ollama** {memory}"
    )


def _run(question: str, mode: str, cfg: Config) -> tuple[str, list[dict[str, Any]], str]:
    try:
        result = ask.answer(question, mode, cfg)
    except ask.ModeUnavailable as err:
        return f"Mode {mode} is unavailable: {err.reason}", [], ""
    except httpx.HTTPError as err:
        return f"Cannot reach Ollama: {err}", [], ""
    return result["answer"], result["trace"], _stats(result)


def _turn(question: str, mode: str, cfg: Config) -> tuple[str, Any]:
    """One chat turn: the assistant message text and the trace for the side panel."""
    # Compare asks MeMo and RAG; every other mode is a single answer.
    if mode != "compare":
        text, trace, stats = _run(question, mode, cfg)
        return (f"{text}\n\n*{stats}*" if stats else text), trace
    parts, traces = [], {}
    for label, m in (("MeMo", "meme"), ("RAG", "rag")):
        text, traces[label], stats = _run(question, m, cfg)
        parts.append(f"**{label}**\n\n{text}" + (f"\n\n*{stats}*" if stats else ""))
    return "\n\n---\n\n".join(parts), traces


def build_app(cfg: Config) -> gr.Blocks:
    modes = ask.available_modes(cfg)
    mode_choices = [
        (m if info["enabled"] else f"{m} (unavailable: {info['reason']})", m)
        for m, info in modes.items()
    ]
    try:
        installed = models.list_ollama_models()
    except httpx.HTTPError:
        installed = []
    executives = sorted({cfg.executive.model, *installed})
    memory_bases = [(b.ollama_name, b.hf_id) for b in models.load_memory_bases()]

    def respond(question: str, history: list[dict[str, Any]], mode: str, executive: str, base: str):
        if not question.strip():
            return history, "", None
        run_cfg = replace(
            cfg,
            executive=replace(cfg.executive, model=executive),
            memory=replace(cfg.memory, base_model=base),
        )
        text, trace = _turn(question, mode, run_cfg)
        history = [
            *history,
            {"role": "user", "content": question},
            {"role": "assistant", "content": text},
        ]
        return history, "", trace

    with gr.Blocks(title="citemind") as demo:
        gr.Markdown("# citemind")
        status = gr.Markdown()
        with gr.Row():
            executive = gr.Dropdown(executives, value=cfg.executive.model, label="Executive model")
            memory = gr.Dropdown(
                memory_bases, value=cfg.memory.base_model, label="Memory base model"
            )
        mode = gr.Radio(mode_choices, value="rag", label="Mode")
        chat = gr.Chatbot(label="Conversation", height=420)
        with gr.Accordion("Trace (latest answer)", open=False):
            trace = gr.JSON(label="Trace")
        question = gr.Textbox(label="Question", lines=2)
        go = gr.Button("Ask", variant="primary")
        inputs = [question, chat, mode, executive, memory]
        outputs = [chat, question, trace]
        go.click(respond, inputs, outputs)
        question.submit(respond, inputs, outputs)
        demo.load(lambda: _status_line(cfg), outputs=status)
    return demo


def serve(cfg: Config) -> None:
    build_app(cfg).launch(server_name=cfg.ui.host, server_port=cfg.ui.port)

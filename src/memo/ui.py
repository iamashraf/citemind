"""Gradio demo page. Wiring only: every answer, status and model list comes from other modules."""

from dataclasses import replace
from typing import Any

import gradio as gr
import httpx

from memo import ask, models
from memo.config import Config


def _stats(result: dict[str, Any]) -> str:
    return f"{result['model_calls']} model calls, {result['latency_ms']} ms"


def _status_line(cfg: Config) -> str:
    s = ask.status(cfg)
    run = s["latest_run"]
    run_text = f"{run['run']} (recall {run['recall']})" if run else "none"
    memory = "yes" if s["memory_in_ollama"] else "no"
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

    def respond(question: str, mode: str, executive: str, memory_base: str):
        run_cfg = replace(
            cfg,
            executive=replace(cfg.executive, model=executive),
            memory=replace(cfg.memory, base_model=memory_base),
        )
        # Compare asks MeMo and RAG; every other mode is a single column.
        left, right = ("meme", "rag") if mode == "compare" else (mode, None)
        a = _run(question, left, run_cfg)
        b = _run(question, right, run_cfg) if right else ("", [], "")
        return (*a, *b)

    with gr.Blocks(title="ask-MeMo") as demo:
        gr.Markdown("# ask-MeMo")
        status = gr.Markdown()
        with gr.Row():
            executive = gr.Dropdown(executives, value=cfg.executive.model, label="Executive model")
            memory = gr.Dropdown(
                memory_bases, value=cfg.memory.base_model, label="Memory base model"
            )
        question = gr.Textbox(label="Question", lines=2)
        mode = gr.Radio(mode_choices, value="rag", label="Mode")
        go = gr.Button("Ask", variant="primary")
        with gr.Row():
            with gr.Column():
                answer_l = gr.Textbox(label="Answer", interactive=False)
                stats_l = gr.Markdown()
                trace_l = gr.JSON(label="Trace")
            with gr.Column():
                answer_r = gr.Textbox(label="RAG answer (Compare only)", interactive=False)
                stats_r = gr.Markdown()
                trace_r = gr.JSON(label="RAG trace")
        outputs = [answer_l, trace_l, stats_l, answer_r, trace_r, stats_r]
        go.click(respond, [question, mode, executive, memory], outputs)
        question.submit(respond, [question, mode, executive, memory], outputs)
        demo.load(lambda: _status_line(cfg), outputs=status)
    return demo


def serve(cfg: Config) -> None:
    build_app(cfg).launch(server_name=cfg.ui.host, server_port=cfg.ui.port)

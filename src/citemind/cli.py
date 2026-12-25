import json
import subprocess
from pathlib import Path
from typing import Annotated

import httpx
import typer

from citemind import ask as ask_mod
from citemind import corpus, models, rag
from citemind import serve as serve_mod
from citemind import train as train_mod
from citemind.cli_answerability import app as answerability_app
from citemind.cli_bundle import bundle_put_cmd
from citemind.cli_decline import answerable_cmd, decline_cmd, mix_cmd
from citemind.cli_provider import provider as provider_cmd
from citemind.config import DEFAULT_PATH, load_config
from citemind.generate import generator, records, run
from citemind.llm import CachedClient, OllamaClient, make_client
from citemind.provider.calibrate import calibrate as calibrate_cmd

CHUNKS_PATH = Path("data/corpus/chunks.jsonl")
GEN_NUM_CTX = 16384  # pass 2 and 4 prompts list dozens of pairs

app = typer.Typer(
    help="Teach a small local model one novel and compare it with RAG.", no_args_is_help=True
)


app.command("provider")(provider_cmd)
app.command("calibrate")(calibrate_cmd)
app.command("decline")(decline_cmd)
app.command("answerable")(answerable_cmd)
app.command("mix")(mix_cmd)
app.command("bundle-put")(bundle_put_cmd)
app.add_typer(answerability_app, name="answerability")

Pick = Annotated[str | None, typer.Option(help="Ollama model name to save.")]


@app.command("models")
def models_cmd(
    generator: Pick = None,
    executive: Pick = None,
    judge: Pick = None,
    embedding: Pick = None,
) -> None:
    """List Ollama models and Memory bases; save picks to config.yaml."""
    picks = {
        k: v
        for k, v in {
            "generator": generator,
            "executive": executive,
            "judge": judge,
            "embedding": embedding,
        }.items()
        if v
    }
    try:
        installed = models.list_ollama_models()
    except httpx.HTTPError as err:
        typer.echo(f"Cannot reach Ollama: {err}", err=True)
        raise typer.Exit(1) from err

    for name, model in picks.items():
        if model not in installed:
            raise typer.BadParameter(f"{model} is not installed in Ollama", param_hint=f"--{name}")
    if picks:
        models.save_picks(picks)

    typer.echo("Installed in Ollama:")
    for name in installed:
        typer.echo(f"  {name}")
    typer.echo("\nMemory bases (models.yaml):")
    for base in models.load_memory_bases():
        typer.echo(f"  {base.ollama_name}  {base.hf_id}  {base.license}")
    cfg = load_config(DEFAULT_PATH)
    typer.echo("\nCurrent picks (config.yaml):")
    typer.echo(f"  generator  {cfg.generator.model}")
    typer.echo(f"  executive  {cfg.executive.model}")
    typer.echo(f"  judge      {cfg.eval.judge_model}")
    typer.echo(f"  embedding  {cfg.rag.embedding_model}")


@app.command()
def prep() -> None:
    """Chunk the Markdown documents into data/corpus/chunks.jsonl."""
    cfg = load_config(DEFAULT_PATH).corpus
    folder = Path(cfg.path)
    if not folder.is_dir():
        typer.echo(f"Missing folder {folder}. Set corpus.path in config.yaml.", err=True)
        raise typer.Exit(1)
    chunks = corpus.build_chunks(folder, cfg.chunk_tokens, cfg.overlap_tokens)
    corpus.write_chunks(chunks, CHUNKS_PATH)
    typer.echo(f"Wrote {len(chunks)} chunks to {CHUNKS_PATH}")


@app.command()
def index() -> None:
    """Embed the chunks for RAG mode into data/corpus/index.npz."""
    cfg = load_config(DEFAULT_PATH).rag
    try:
        rebuilt = rag.build_index(OllamaClient(cfg.embedding_model))
    except httpx.HTTPError as err:
        typer.echo(f"Embedding failed: {err}", err=True)
        raise typer.Exit(1) from err
    typer.echo(f"Index {'rebuilt' if rebuilt else 'is up to date'}: {rag.INDEX_PATH}")


@app.command()
def gen(
    pass_no: Annotated[
        int | None, typer.Option("--pass", min=1, max=5, help="Run only this pass.")
    ] = None,
    workers: Annotated[int, typer.Option(help="Parallel generator calls.")] = 1,
    samples: Annotated[int, typer.Option(min=1, help="Pass 1 samples per chunk.")] = 1,
) -> None:
    """Generate question and answer pairs; writes data/qa/final.jsonl."""
    cfg = load_config(DEFAULT_PATH).generator
    client = CachedClient(make_client(cfg.backend, cfg.model, num_ctx=GEN_NUM_CTX))
    gen_ = generator.Generator(client, workers=workers)
    try:
        report = run.run(gen_, corpus.read_chunks(CHUNKS_PATH), records.QA_DIR, pass_no, samples)
    except httpx.HTTPError as err:
        typer.echo(f"Generator call failed (rerun to resume): {err}", err=True)
        raise typer.Exit(1) from err
    typer.echo("\n".join(report))


@app.command()
def train(
    types: Annotated[
        str | None,
        typer.Option(help="Comma-separated pair types to train on, e.g. direct,indirect."),
    ] = None,
) -> None:
    """Train the Memory with LoRA on data/qa/final.jsonl and check recall."""
    wanted = set(types.split(",")) if types else None
    try:
        m = train_mod.run(
            load_config(DEFAULT_PATH), ask_mod.QA_PATH, ask_mod.RUNS_DIR, types=wanted
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        typer.echo(f"Training failed: {err}", err=True)
        raise typer.Exit(1) from err
    typer.echo(f"Run {m['run']}: {m['train_pairs']} train, {m['valid_pairs']} valid pairs")
    typer.echo(f"Recall {m['near']}/{m['checked']} near, {m['exact']} exact: {m['recall']:.0%}")
    typer.echo(f"Gate {m['gate']:.0%}: {'PASS' if m['passed'] else 'FAIL'}")
    if not m["passed"]:
        raise typer.Exit(1)


@app.command()
def serve(run: Annotated[str, typer.Option(help="Run id under runs/.")]) -> None:
    """Fuse a run's adapter, create the Memory in Ollama and smoke test it."""
    try:
        r = serve_mod.run(load_config(DEFAULT_PATH), ask_mod.RUNS_DIR / run)
    except (OSError, subprocess.CalledProcessError, httpx.HTTPError) as err:
        typer.echo(f"Serve failed: {err}", err=True)
        raise typer.Exit(1) from err
    typer.echo(f"Smoke test: {r['agree']}/{r['checked']} agree (need {r['required']})")
    if not r["passed"]:
        raise typer.Exit(1)


@app.command()
def ask(
    question: str,
    mode: Annotated[ask_mod.Mode, typer.Option(help="How to answer.")] = ask_mod.Mode.RAG,
    trace: Annotated[bool, typer.Option(help="Include the retrieved chunks or calls.")] = False,
) -> None:
    """Answer one question and print the result as JSON."""
    try:
        result = ask_mod.answer(question, mode, load_config(DEFAULT_PATH))
    except ask_mod.ModeUnavailable as err:
        typer.echo(f"Mode {mode.value} is unavailable: {err.reason}", err=True)
        raise typer.Exit(1) from err
    except httpx.HTTPError as err:
        typer.echo(f"Cannot reach Ollama: {err}", err=True)
        raise typer.Exit(1) from err
    if not trace:
        del result["trace"]
    typer.echo(json.dumps(result, indent=2))


@app.command("eval")
def eval_cmd(
    # heldout is the final exam: never use it for tuning
    split: Annotated[
        str, typer.Option(help="tune or heldout. Heldout is the final exam.")
    ] = "tune",
) -> None:
    """Run all five systems over data/eval/answers_<split>.jsonl and write reports/<run_id>/."""
    from citemind import eval as eval_mod
    from citemind import eval_questions

    cfg = load_config(DEFAULT_PATH)
    path = eval_questions.eval_path(split)
    if not path.exists():
        typer.echo(f"Missing {path}.", err=True)
        raise typer.Exit(1)
    llm = CachedClient(make_client(cfg.executive.backend, cfg.executive.model, num_ctx=32768))
    base = CachedClient(make_client("ollama", eval_mod.base_ollama_name(cfg)))
    judge = CachedClient(make_client(cfg.eval.judge_backend, cfg.eval.judge_model))
    systems = eval_mod.build_systems(cfg, llm, base, OllamaClient(cfg.rag.embedding_model))
    questions = eval_questions.load_questions(path)
    out = eval_mod.run_eval(cfg, questions, systems, judge)
    typer.echo(f"Wrote {out / 'results.md'}")


@app.command()
def ui() -> None:
    """Start the local demo page."""
    from citemind import ui as ui_mod  # imported here so other commands start without Gradio

    ui_mod.serve(load_config(DEFAULT_PATH))

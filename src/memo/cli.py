from typing import Annotated

import httpx
import typer

from memo import models
from memo.config import DEFAULT_PATH, load_config

app = typer.Typer(
    help="Teach a small local model one novel and compare it with RAG.", no_args_is_help=True
)


@app.callback()
def main() -> None:
    pass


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

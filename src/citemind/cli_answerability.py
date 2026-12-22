"""citemind answerability build: train the optional answerability gate from the corpus."""

from pathlib import Path
from typing import Annotated

import httpx
import typer

from citemind.answerability.build import ABOUT, build, config_block
from citemind.answerability.paths import refuse_eval_paths
from citemind.config import DEFAULT_PATH, load_config
from citemind.llm import OllamaClient
from citemind.provider.answerability import pair_text
from citemind.provider.snapshot import read_folder
from citemind.provider.spans import split_spans

app = typer.Typer(help="The optional answerability gate.", no_args_is_help=True)
GENERATOR = "llama3.1:8b"
COMPUTE_REMINDER = (
    "This run is heavy (a local 8B model, then cross-encoder training). "
    "Add a compute.md row first, so no other job shares the machine."
)


@app.command("build")
def build_cmd(
    config: Annotated[Path, typer.Option(help="Config file.")] = DEFAULT_PATH,
    out: Annotated[Path, typer.Option(help="Where the model goes.")] = Path(
        "data/provider/answerability"
    ),
    work: Annotated[Path, typer.Option(help="Where the generated questions go.")] = Path(
        "data/provider/answerability-work"
    ),
    generate: Annotated[bool, typer.Option(help="Write questions with the local model.")] = False,
    train: Annotated[bool, typer.Option(help="Train, calibrate and write the model.")] = False,
    model: Annotated[str, typer.Option(help="Ollama model that writes the questions.")] = GENERATOR,
    about: Annotated[str, typer.Option(help="One line about the corpus, for the prompts.")] = ABOUT,
) -> None:
    """Build the gate from the corpus sections alone and print the config block to paste.

    Evaluation questions are never read. --generate needs Ollama; --train needs the
    answerability extra (uv sync --extra answerability) and a questions file.
    """
    if not (generate or train):
        typer.echo("Nothing to do: pass --generate, --train or both.", err=True)
        raise typer.Exit(2)
    typer.echo(COMPUTE_REMINDER)
    cfg = load_config(config)
    try:
        refuse_eval_paths(config, out, work, cfg.corpus.path)
        embedder = OllamaClient(cfg.rag.embedding_model, keep_alive="1m")  # leaves by itself
        generator = OllamaClient(model, keep_alive="10m") if generate else None
        trainer = _trainer(cfg.corpus.path) if train else None
        built = build(cfg, work, out, embedder, generator, trainer, about)
    except (ValueError, OSError, httpx.HTTPError) as err:
        typer.echo(f"Cannot build: {err}", err=True)
        raise typer.Exit(1) from err
    if built is None:
        typer.echo(f"Questions written to {work}. Run again with --train.")
        return
    typer.echo(f"{built.counts}\nout-of-fold found rates at min_logit: {built.rates}")
    typer.echo(f"\nPaste into config.yaml:\n{config_block(cfg, out, built)}")


def _trainer(corpus: str):
    try:
        from citemind.answerability.torch_trainer import TorchTrainer
    except ImportError as err:
        raise ValueError("training needs the extra: uv sync --extra answerability") from err
    records, _ = read_folder(Path(corpus))
    text = {
        f"{s.doc_id}#s{s.n}": pair_text(s.title, " > ".join(s.heading_path), s.text)
        for r in records
        for s in split_spans(r)
    }
    return TorchTrainer(text)

"""citemind decline: near-miss decline pairs from a bundle snapshot (stage B of the memory plan)."""

import json
from pathlib import Path
from typing import Annotated

import httpx
import typer

from citemind.config import DEFAULT_PATH, load_config
from citemind.generate import answerable, decline, mix
from citemind.generate.generator import Generator
from citemind.generate.records import read_qa, write_qa
from citemind.heldout import load_questions, stamp_exclusions
from citemind.llm import CachedClient, make_client

NUM_CTX = 16384  # the resident model's context: a different value reloads it and grows the KV cache
HELD = [  # questions the training data must never repeat; add citelab's sets with --held
    Path("data/eval/answers_tune.jsonl"),
    Path("data/eval/answers_heldout.jsonl"),
    Path("evals/data/fresh3.jsonl"),
    Path("evals/data/questions.jsonl"),
    Path("data/eval/citelab_live_regressions.jsonl"),  # copy of citelab l001..l011
]


DEV = Path("data/eval/decline_dev.jsonl")  # its products stay out of the generated questions


def decline_cmd(
    bundle: Annotated[Path, typer.Option(help="Bundle folder (the snapshot citetrail serves).")],
    out: Annotated[Path, typer.Option(help="Run folder: decline.jsonl and record.json.")],
    expect_hash: Annotated[str, typer.Option(help="Snapshot hash the bundle must have.")],
    model: Annotated[
        str, typer.Option(help="Ollama model that is already resident.")
    ] = "gpt-oss:20b",
    per_doc: Annotated[
        int, typer.Option(min=1, help="Near-miss questions asked per document.")
    ] = 5,
    held: Annotated[list[Path] | None, typer.Option(help="More held-out question files.")] = None,
    samples: Annotated[int, typer.Option(min=1, help="Samples per document.")] = 1,
) -> None:
    """Write near-miss questions the bundle does not answer. One stream, a checked prompt each."""
    files = [*HELD, *(held or [])]
    if missing := [str(f) for f in files if not f.is_file()]:
        typer.echo(f"Held-out file not found: {', '.join(missing)}", err=True)
        raise typer.Exit(2)
    gen = Generator(CachedClient(make_client("ollama", model, num_ctx=NUM_CTX)), workers=1)
    try:
        record = decline.run(
            gen, bundle, out, load_questions(files), per_doc, expect_hash, samples, DEV
        )
    except (ValueError, httpx.HTTPError) as err:  # includes PromptTooLong and a changed snapshot
        typer.echo(f"Decline generation failed: {err}", err=True)
        raise typer.Exit(1) from err
    record = stamp_exclusions(out / "record.json", files)
    typer.echo(f"kept {record['kept']} of {record['generated']}")
    typer.echo(f"max prompt {record['max_prompt_tokens']} tokens, {record['calls']} calls")


def answerable_cmd(
    bundle: Annotated[Path, typer.Option(help="Bundle folder (the snapshot citetrail serves).")],
    out: Annotated[Path, typer.Option(help="Run folder: passes, answerable.jsonl, record.json.")],
    expect_hash: Annotated[str, typer.Option(help="Snapshot hash the bundle must have.")],
    model: Annotated[
        str, typer.Option(help="Ollama model that is already resident.")
    ] = "gpt-oss:20b",
    held: Annotated[list[Path] | None, typer.Option(help="More held-out question files.")] = None,
    pre_verify: Annotated[int, typer.Option(help="Verify at most this many extracted pairs.")] = 0,
) -> None:
    """Answerable pairs from the bundle with the five passes. One stream, a checked prompt each."""
    files = [*HELD, *(held or [])]
    if missing := [str(f) for f in files if not f.is_file()]:
        typer.echo(f"Held-out file not found: {', '.join(missing)}", err=True)
        raise typer.Exit(2)
    stats: dict = {}
    client = decline.Counted(CachedClient(make_client("ollama", model, num_ctx=NUM_CTX)), stats)
    corpus_cfg = load_config(DEFAULT_PATH).corpus
    try:
        record = answerable.run(
            Generator(client, workers=1), bundle, out, load_questions(files),
            corpus_cfg.chunk_tokens, corpus_cfg.overlap_tokens, expect_hash, stats,
            pre_verify or None,
        )  # fmt: skip
    except (ValueError, decline.PromptTooLong, httpx.HTTPError) as err:
        typer.echo(f"Answerable generation failed (rerun to resume): {err}", err=True)
        raise typer.Exit(1) from err
    record = stamp_exclusions(out / "record.json", files)
    typer.echo(f"kept {record['kept']} of {record['final']}: {record['by_type']}")
    typer.echo(f"max prompt {record['max_prompt_tokens']} tokens, {record['calls']} calls")


def mix_cmd(
    answerable_file: Annotated[Path, typer.Option("--answerable", help="answerable.jsonl")],
    decline_file: Annotated[Path, typer.Option("--decline", help="decline.jsonl")],
    cap: Annotated[int, typer.Option(help="Cap the answerable side to about this many pairs.")] = 0,
    write: Annotated[
        Path | None, typer.Option(help="Write the capped answerable file here.")
    ] = None,
) -> None:
    """Counts by type and the decline share against the planned 15 to 20 percent."""
    pairs = read_qa(answerable_file)
    if cap:
        pairs = mix.cap(pairs, cap)
    if write:
        write_qa(write, pairs)
    typer.echo(json.dumps(mix.report(pairs, read_qa(decline_file)), indent=1))

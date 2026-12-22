"""citemind provider: serve /v1/ground to a host such as Synapse."""

import logging
from pathlib import Path
from typing import Annotated

import httpx
import typer

from citemind.config import DEFAULT_PATH, load_config
from citemind.llm import OllamaClient
from citemind.provider.server import auth, http
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.snapshot import build_snapshot


def provider(
    config: Annotated[Path, typer.Option(help="Config file.")] = DEFAULT_PATH,
) -> None:
    """Embed the corpus and serve /v1/ground and /v1/capabilities until stopped.

    The corpus is read once: restart after any change to it.
    """
    cfg = load_config(config)
    p = cfg.provider
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        embedder = OllamaClient(cfg.rag.embedding_model)
        retriever = SnapshotRetriever(
            build_snapshot(Path(cfg.corpus.path), embedder), embedder, p.name
        )
        reloader = auth.TlsReloader(p.tls) if p.tls else None
        server = http.make_server(p, retriever, auth.load_token(p.token_file), reloader)
    except (ValueError, OSError, httpx.HTTPError) as err:
        typer.echo(f"Cannot start the provider: {err}", err=True)
        raise typer.Exit(1) from err
    where = f"{p.host}:{server.server_port}"
    typer.echo(f"Serving {p.name} on {where} (index {retriever.index_version[:12]})")
    if skipped := retriever.snapshot.skipped:
        typer.echo(f"Skipped {len(skipped)} documents (ids and reasons in the log)", err=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()

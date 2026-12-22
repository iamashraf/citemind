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
from citemind.provider.store import DocumentStore


def provider(
    config: Annotated[Path, typer.Option(help="Config file.")] = DEFAULT_PATH,
) -> None:
    """Embed the corpus and serve /v1/ground and /v1/capabilities until stopped.

    Without provider.write_token_file the corpus is read once: restart after any change to it.
    With it, /v1/documents accepts writes into provider.ingest_dir, seeded once from the corpus.
    """
    cfg = load_config(config)
    p = cfg.provider
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    store = None
    try:
        embedder = OllamaClient(cfg.rag.embedding_model)
        if p.write_token_file:
            if not p.ingest_dir:
                raise ValueError("provider.ingest_dir is needed when write_token_file is set")
            allowed = None if p.ingest_labels is None else frozenset(p.ingest_labels)
            lim = p.limits
            store = DocumentStore(
                Path(p.ingest_dir), embedder, Path(cfg.corpus.path), allowed,
                lim.max_document_bytes, lim.max_documents,
            )  # fmt: skip
            snapshot = store.start()
        else:
            snapshot = build_snapshot(Path(cfg.corpus.path), embedder)
        retriever = SnapshotRetriever(snapshot, embedder, p.name)
        reloader = auth.TlsReloader(p.tls) if p.tls else None
        write_token = auth.load_token(p.write_token_file) if p.write_token_file else None
        server = http.make_server(
            p,
            retriever,
            auth.load_token(p.token_file),
            reloader,
            store,
            write_token,
            cfg.rag.embedding_model,
        )
    except (ValueError, OSError, httpx.HTTPError) as err:
        if store:
            store.close()
        typer.echo(f"Cannot start the provider: {err}", err=True)
        raise typer.Exit(1) from err
    if store:  # a write swaps the whole retriever, so one request never mixes two corpora
        store.on_change = lambda snap: setattr(
            server, "retriever", SnapshotRetriever(snap, embedder, p.name)
        )
    where = f"{p.host}:{server.server_port}"
    ingest = "ingest on" if store else "read only"
    typer.echo(f"Serving {p.name} on {where}, {ingest} (index {retriever.index_version[:12]})")
    if skipped := retriever.snapshot.skipped:
        typer.echo(f"Skipped {len(skipped)} documents (ids and reasons in the log)", err=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
        if store:
            store.close()

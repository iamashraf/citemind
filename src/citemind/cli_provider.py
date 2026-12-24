"""citemind provider: serve /v1/ground to a host such as Synapse."""

import logging
import threading
from pathlib import Path
from typing import Annotated

import httpx
import typer

from citemind.config import DEFAULT_PATH, load_config
from citemind.llm import Embedder, OllamaClient
from citemind.provider.answerability import load_gate
from citemind.provider import purge_ledger
from citemind.provider.server import auth, http
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.snapshot import NO_VECTORS, build_snapshot, derive, embed_texts
from citemind.provider.store import DocumentStore
from citemind.provider.vector_cache import CachedEmbedder

log = logging.getLogger("citemind.provider")
WARM_TIMEOUT_S = 60.0  # a cold model load can take a while


def warm_up(embedder: Embedder) -> None:
    """Load the embedding model now, so the first request does not pay for it. Never raises."""
    try:
        embedder.embed(["warm-up"], WARM_TIMEOUT_S)
    except (httpx.HTTPError, OSError, ValueError, KeyError) as err:
        log.warning("embedding warm-up failed: %s", type(err).__name__)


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
    store = gate = None
    try:
        gate = load_gate(p)  # first: a bad model dir fails before the corpus is embedded
        embedder = OllamaClient(cfg.rag.embedding_model, keep_alive=p.embed_keep_alive)
        threading.Thread(target=warm_up, args=(embedder,), daemon=True).start()  # beside the load
        cache_dir = p.ingest_dir if p.write_token_file else p.vector_cache_dir
        cached = CachedEmbedder(embedder, Path(cache_dir) / "vectors.npz") if cache_dir else None
        builder = cached or embedder
        if p.write_token_file:
            if not p.ingest_dir:
                raise ValueError("provider.ingest_dir is needed when write_token_file is set")
            allowed = None if p.ingest_labels is None else frozenset(p.ingest_labels)
            lim = p.limits
            store = DocumentStore(
                Path(p.ingest_dir), builder, Path(cfg.corpus.path), allowed,
                lim.max_document_bytes, lim.max_documents, max_total_spans=lim.max_total_spans,
                max_total_vectors=lim.max_total_vectors,
            )  # fmt: skip
            snapshot = store.start()
        else:
            lim = p.limits
            snapshot = build_snapshot(
                Path(cfg.corpus.path), builder, lim.max_total_spans, lim.max_total_vectors
            )
            if p.ingest_dir:  # a purged seeded id must stay hidden when ingest is turned off
                purged = frozenset(purge_ledger.load(Path(p.ingest_dir)))
                if purged & {s.doc_id for s in snapshot.spans}:
                    snapshot = derive(snapshot, purged, [], NO_VECTORS, cfg.rag.embedding_model)
        if cached:
            cached.save(embed_texts(snapshot.spans))  # only live spans stay
        if gate:
            gate.warn_if_corpus_differs(snapshot.spans)
        retriever = SnapshotRetriever(snapshot, embedder, p.name, p.scope)
        reloader = auth.TlsReloader(p.tls) if p.tls else None
        write_token = auth.load_token(p.write_token_file) if p.write_token_file else None
        purge_token = auth.load_token(p.purge_token_file) if p.purge_token_file else None
        server = http.make_server(
            p,
            retriever,
            auth.load_token(p.token_file),
            reloader,
            store,
            write_token,
            cfg.rag.embedding_model,
            gate,
            purge_token,
        )
    except (ValueError, OSError, httpx.HTTPError) as err:
        if store:
            store.close()
        if gate:
            gate.close()
        typer.echo(f"Cannot start the provider: {err}", err=True)
        raise typer.Exit(1) from err
    if store:  # a write swaps the whole retriever, so one request never mixes two corpora

        def swap(snap):
            server.retriever = SnapshotRetriever(snap, embedder, p.name, p.scope)
            if cached:
                cached.save()  # the committed write's vectors

        store.on_change = swap
    where = f"{p.host}:{server.server_port}"
    ingest = "ingest on" if store else "read only"
    gate = ", answerability gate on" if p.answerability else ""
    index = retriever.index_version[:12]
    typer.echo(f"Serving {p.name} on {where}, {ingest}{gate} (index {index})")
    if skipped := retriever.snapshot.skipped:
        typer.echo(f"Skipped {len(skipped)} documents (ids and reasons in the log)", err=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
        if store:
            store.close()
    finally:
        if gate:
            gate.close()  # the scorer thread is a daemon: a hung scorer cannot hold the exit

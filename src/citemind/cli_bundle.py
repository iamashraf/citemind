"""citemind bundle-put: load citetrail's bundle into a running provider through the ingest API."""

import http.client
import json
import ssl
from pathlib import Path
from typing import Annotated

import typer

from citemind import bundle_put
from citemind.heldout import snapshot_hash


def bundle_put_cmd(
    bundle: Annotated[Path, typer.Option(help="The bundle folder (citetrail's snapshot).")],
    expect_hash: Annotated[str, typer.Option(help="Snapshot hash the bundle must have.")],
    port: Annotated[int, typer.Option(help="Port of the scratch or target provider.")],
    ca: Annotated[Path, typer.Option(help="CA that signed the server.")],
    cert: Annotated[Path, typer.Option(help="Ingest client certificate.")],
    key: Annotated[Path, typer.Option(help="Ingest client key.")],
    token_file: Annotated[Path, typer.Option(help="Write token file.")],
    out: Annotated[Path, typer.Option(help="Where to write the manifest (hashes, cuts).")],
    host: str = "127.0.0.1",
) -> None:
    """PUT every bundle document, check each served sha256, write the manifest."""
    digest = snapshot_hash(bundle)
    if digest != expect_hash:
        typer.echo(f"Snapshot is {digest}, expected {expect_hash}", err=True)
        raise typer.Exit(1)
    ctx = ssl.create_default_context(cafile=str(ca))
    ctx.load_cert_chain(str(cert), str(key))
    token = token_file.read_text().strip()

    def send(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPSConnection(host, port, context=ctx, timeout=60)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        conn.request(method, path, json.dumps(body) if body is not None else None, headers)
        reply = conn.getresponse()
        data = reply.read()
        return reply.status, json.loads(data) if data else {}

    docs = bundle_put.documents(bundle)
    try:
        bundle_put.put_all(send, docs)
    except ValueError as err:
        typer.echo(f"Bundle load failed: {err}", err=True)
        raise typer.Exit(1) from err
    out.write_text(json.dumps(bundle_put.manifest(bundle, digest), indent=1))
    cut = sum(d["related_cut"] for d in docs)
    typer.echo(f"{len(docs)} documents loaded, {cut} had the Related footer cut: {out}")

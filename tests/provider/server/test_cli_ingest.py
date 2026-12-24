"""citemind provider with provider.write_token_file set: the store is wired, ingest is on."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from citemind import cli_provider
from citemind.cli import app
from citemind.provider import purge_ledger
from citemind.provider.server import http


def config(tmp_path, **provider):
    raw = yaml.safe_load((Path(__file__).parents[3] / "config.yaml").read_text())
    (tmp_path / "corpus").mkdir(exist_ok=True)
    (tmp_path / "read").write_text("read-token")
    (tmp_path / "write").write_text("write-token")
    raw["corpus"]["path"] = str(tmp_path / "corpus")
    raw["provider"] |= {
        "port": 0,
        "token_file": str(tmp_path / "read"),
        "vector_cache_dir": str(tmp_path / "vec"),
    } | provider
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def run(tmp_path, monkeypatch, embedder, **provider):
    monkeypatch.setattr("citemind.cli_provider.OllamaClient", lambda *a, **k: embedder)

    def stop(self, *a):
        raise KeyboardInterrupt

    monkeypatch.setattr(http._Server, "serve_forever", stop)
    return CliRunner().invoke(app, ["provider", "--config", str(config(tmp_path, **provider))])


def test_ingest_is_on_only_with_a_write_token_file(tmp_path, monkeypatch, embedder):
    off = run(tmp_path, monkeypatch, embedder)
    assert off.exit_code == 0 and "read only" in off.output
    on = run(
        tmp_path, monkeypatch, embedder,
        write_token_file=str(tmp_path / "write"), ingest_dir=str(tmp_path / "store"),
    )  # fmt: skip
    assert on.exit_code == 0 and "ingest on" in on.output and (tmp_path / "store").is_dir()


def test_the_cache_is_written_and_a_corpus_over_the_cap_is_refused(tmp_path, monkeypatch, embedder):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "a.md").write_text(
        "---\naudience: public\neffective_date: 2026-01-01\n---\n# A\n\nBody.\n"
    )
    ok = run(tmp_path, monkeypatch, embedder)
    assert ok.exit_code == 0 and (tmp_path / "vec" / "vectors.npz").exists()
    fits = run(tmp_path, monkeypatch, embedder, limits={"max_total_spans": 1})
    assert fits.exit_code == 0  # one span fits
    (tmp_path / "corpus" / "b.md").write_text(
        "---\naudience: public\neffective_date: 2026-01-01\n---\n# B\n\nBody.\n"
    )
    full = run(tmp_path, monkeypatch, embedder, limits={"max_total_spans": 1})
    assert full.exit_code == 1 and "max_total_spans" in full.output


def test_refuses_without_an_ingest_dir_or_with_equal_tokens(tmp_path, monkeypatch, embedder):
    bad = run(tmp_path, monkeypatch, embedder, write_token_file=str(tmp_path / "write"))
    assert bad.exit_code == 1 and "ingest_dir" in bad.output
    same = run(
        tmp_path, monkeypatch, embedder, write_token_file=str(tmp_path / "read"),
        ingest_dir=str(tmp_path / "store"),
    )  # fmt: skip
    assert same.exit_code == 1 and "must differ" in same.output


def test_a_purge_token_file_is_a_third_token_and_needs_ingest(tmp_path, monkeypatch, embedder):
    (tmp_path / "purge").write_text("purge-token")
    ingest = {"write_token_file": str(tmp_path / "write"), "ingest_dir": str(tmp_path / "store")}
    ok = run(tmp_path, monkeypatch, embedder, purge_token_file=str(tmp_path / "purge"), **ingest)
    assert ok.exit_code == 0 and "ingest on" in ok.output
    same = run(tmp_path, monkeypatch, embedder, purge_token_file=str(tmp_path / "write"), **ingest)
    assert same.exit_code == 1 and "must differ" in same.output
    alone = run(tmp_path, monkeypatch, embedder, purge_token_file=str(tmp_path / "purge"))
    assert alone.exit_code == 1 and "needs ingest" in alone.output


def test_read_only_mode_does_not_serve_ids_in_a_purge_ledger(tmp_path, monkeypatch, embedder):
    doc = "---\naudience: public\neffective_date: 2026-01-01\n---\n# {}\n\nBody.\n"
    for name in ("a", "b"):
        (tmp_path / "corpus").mkdir(exist_ok=True)
        (tmp_path / "corpus" / f"{name}.md").write_text(doc.format(name.upper()))
    purge_ledger.save(tmp_path / "store", {"a": {"id": "a"}})  # beside the dir, as ingest writes it
    seen = []
    real = cli_provider.SnapshotRetriever
    monkeypatch.setattr(
        cli_provider, "SnapshotRetriever", lambda snap, *a: seen.append(snap) or real(snap, *a)
    )
    run(tmp_path, monkeypatch, embedder, ingest_dir=str(tmp_path / "store"), answerability=None)
    assert {s.doc_id for s in seen[0].spans} == {"b"}

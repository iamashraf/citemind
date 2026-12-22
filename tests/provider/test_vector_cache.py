"""Vectors survive a restart: only changed spans are embedded, and no text is on disk."""

import numpy as np
from kit import FEE, LOAN

from citemind.provider.snapshot import build_snapshot
from citemind.provider.store import DocumentStore
from citemind.provider.vector_cache import CachedEmbedder


def cached(emb, tmp_path):
    return CachedEmbedder(emb, tmp_path / "cache" / "vectors.npz")


def test_a_warm_restart_embeds_nothing_and_gives_the_same_vectors(
    tmp_path, embedder, counting, write_docs, doc
):
    corpus = write_docs({"a.md": doc("Fees", "Late fee."), "b.md": doc("Loans", "Rate.")})
    first = cached(counting, tmp_path)
    cold = build_snapshot(corpus, first)
    first.save([s.embed_text for s in cold.spans])
    assert counting.texts
    counting.texts.clear()
    warm = build_snapshot(corpus, cached(counting, tmp_path))
    assert counting.texts == []
    assert np.array_equal(warm.vectors, cold.vectors)


def test_only_a_changed_span_is_embedded(tmp_path, counting, write_docs, doc):
    corpus = write_docs({"a.md": doc("Fees", "Late fee."), "b.md": doc("Loans", "Rate.")})
    first = cached(counting, tmp_path)
    first.save([s.embed_text for s in build_snapshot(corpus, first).spans])
    counting.texts.clear()
    (corpus / "b.md").write_text(doc("Loans", "A new rate."))
    snap = build_snapshot(corpus, cached(counting, tmp_path))
    assert counting.texts and all("a.md" not in t and "Late fee" not in t for t in counting.texts)
    assert len(counting.texts) < len(snap.spans)


def test_the_file_holds_no_text_and_no_temp_is_left(tmp_path, embedder):
    cache = cached(embedder, tmp_path)
    cache.embed(["SECRET late payment fee"])
    cache.save()
    files = list((tmp_path / "cache").iterdir())
    assert [f.name for f in files] == ["vectors.npz"]
    assert b"SECRET" not in files[0].read_bytes() and files[0].stat().st_mode & 0o077 == 0


def test_a_damaged_or_foreign_file_is_rebuilt(tmp_path, embedder, counting):
    cache = cached(embedder, tmp_path)
    cache.embed(["x"])
    cache.save()
    path = tmp_path / "cache" / "vectors.npz"
    path.write_bytes(path.read_bytes()[:40])  # cut off
    again = cached(counting, tmp_path)
    assert np.allclose(again.embed(["x"]), embedder.embed(["x"])) and counting.texts == ["x"]
    path.write_bytes(b"not a zip")
    assert cached(counting, tmp_path)._rows == {}
    counting.model = "other-model"
    cache = cached(embedder, tmp_path)
    cache.embed(["x"])
    cache.save()
    assert cached(counting, tmp_path)._rows == {}  # written for fake-bag, read as other-model


def test_save_drops_what_is_not_live_and_survives_a_write_error(tmp_path, embedder):
    cache = cached(embedder, tmp_path)
    cache.embed(["keep", "drop"])
    cache.save(["keep"])
    assert set(cached(embedder, tmp_path)._rows) == {cache.key("keep")}
    (tmp_path / "blocked").write_text("a file, not a dir")
    broken = CachedEmbedder(embedder, tmp_path / "blocked" / "vectors.npz")
    broken.embed(["x"])
    broken.save()  # logged, not raised


def test_a_store_restart_embeds_only_the_new_write(tmp_path, counting, put_body):
    first = cached(counting, tmp_path)
    store = DocumentStore(tmp_path / "ing", first)
    store.on_change = lambda snap: first.save()
    store.start()
    store.put("fees", put_body(FEE))
    store.close()
    counting.texts.clear()
    second = cached(counting, tmp_path)
    again = DocumentStore(tmp_path / "ing", second)
    again.start()
    again.close()
    assert counting.texts == []
    assert [s.doc_id for s in again.snapshot.spans] == ["fees"]
    assert LOAN  # kit import used by sibling tests

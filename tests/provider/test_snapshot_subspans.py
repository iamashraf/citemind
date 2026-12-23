"""A section is also embedded by its paragraphs, items and rows, and scores its best vector."""

import numpy as np
import pytest
from kit import ALL, rejected

from citemind.provider import snapshot as snapshot_module
from citemind.provider.snapshot import build_snapshot
from citemind.provider.subspans import SCHEME

TWO = "First paragraph about cheques.\n\nSecond paragraph about lounges and many other words."


def test_a_sub_span_lifts_its_section_and_the_evidence_stays_the_whole_section(
    write_docs, doc, embedder
):
    snap = build_snapshot(write_docs({"a.md": doc(body=TWO)}), embedder)
    query = embedder.embed(["Fees > Fees\nFirst paragraph about cheques."])[0]
    (span, score), *_ = snap.search(query, ALL, 1)
    plain = float(snap.vectors[0] @ (np.array(query) / np.linalg.norm(query)))
    assert score > plain and score == pytest.approx(1.0, abs=1e-5)
    assert span.text.endswith("many other words.") and "First paragraph" in span.text


def test_vector_rows_line_up_with_the_texts_and_cache_keys_include_the_sub_span(
    write_docs, doc, counting
):
    snap = build_snapshot(
        write_docs({"a.md": doc(body=TWO), "b.md": doc(body="One only.")}), counting
    )
    assert len(snap.vectors) == 2 and len(snap.sub_vectors) == 2  # b has no sub-span
    assert set(snap.sub_owner) == {0}
    assert "Fees > Fees\nFirst paragraph about cheques." in counting.texts


def test_the_embedding_scheme_is_part_of_the_index_version(write_docs, doc, embedder, monkeypatch):
    folder = write_docs({"a.md": doc(body=TWO)})
    before = build_snapshot(folder, embedder).index_version
    monkeypatch.setattr(snapshot_module, "SCHEME", SCHEME + "-next")
    assert build_snapshot(folder, embedder).index_version != before


def test_the_total_vector_cap_counts_sub_spans_and_refuses_before_embedding(
    write_docs, doc, counting
):
    folder = write_docs({"a.md": doc(body=TWO)})
    with pytest.raises(ValueError, match="max_total_vectors"):
        build_snapshot(folder, counting, max_total_spans=10, max_total_vectors=2)
    assert counting.texts == []
    assert build_snapshot(folder, counting, max_total_spans=10, max_total_vectors=3)


def test_a_put_counts_sub_span_vectors_against_both_caps(make_store, put_body, counting):
    text = "# Doc\n\nIntro.\n\nMore intro.\n"  # 1 span, 3 vectors
    store = make_store(emb=counting, max_total_vectors=5)
    assert store.put("a", put_body(text))[1] == "applied"
    spent, version = len(counting.texts), store.snapshot.index_version
    want = (413, "too_many_spans", "total")
    assert rejected(lambda: store.put("b", put_body(text))) == want
    assert rejected(lambda: store.put("b", put_body(text), dry_run=True)) == want
    assert len(counting.texts) == spent and store.snapshot.index_version == version
    again = put_body("# Doc\n\nIntro two.\n\nMore intro two.\n", revision=2)
    assert store.put("a", again)[1] == "applied"  # replacing frees the old vectors


def test_one_document_may_not_embed_more_than_four_vectors_per_span(make_store, put_body, counting):
    store = make_store(emb=counting, max_document_bytes=1024)  # 2 spans, so 8 vectors
    rows = "".join(f"- item {i}\n" for i in range(9))
    want = (413, "too_many_spans", "text")
    assert rejected(lambda: store.put("big", put_body(f"# Doc\n\n{rows}"))) == want
    assert counting.texts == []
    assert store.put("ok", put_body(f"# Doc\n\n{rows[: -2 * 9]}"))[1] == "applied"


def test_derive_keeps_every_remaining_sub_span_on_its_own_section(make_store, put_body, embedder):
    store = make_store()
    one = "# Zebra\n\nStripes alone.\n\nHooves too.\n"
    two = "# Apple\n\nOrchard fruit.\n\nRed skin.\n"
    store.put("zebra", put_body(one))
    store.put("apple", put_body(two))
    snap = store.snapshot
    assert [s.doc_id for s in snap.spans] == ["apple", "zebra"]
    assert list(snap.sub_owner[snap.sub_owner == 0]) == [0, 0] and set(snap.sub_owner) == {0, 1}
    store.withdraw("apple")
    snap = store.snapshot
    assert [s.doc_id for s in snap.spans] == ["zebra"] and set(snap.sub_owner) == {0}
    assert len(snap.sub_vectors) == 2
    query = embedder.embed(["Zebra > Zebra\nHooves too."])[0]
    assert snap.search(query, ALL, 1)[0][1] == pytest.approx(1.0, abs=1e-5)


def test_a_changed_paragraph_embeds_only_itself_and_its_section(make_store, put_body, counting):
    store = make_store(emb=counting)
    store.put("a", put_body("# Doc\n\nOne.\n\nTwo.\n"))
    counting.texts.clear()
    store.put("a", put_body("# Doc\n\nOne.\n\nTwo changed.\n", revision=2))
    assert sorted(counting.texts) == [
        "Doc > Doc\n# Doc\n\nOne.\n\nTwo changed.",
        "Doc > Doc\nTwo changed.",
    ]

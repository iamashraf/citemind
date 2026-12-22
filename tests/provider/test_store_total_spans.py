"""The whole store has a span cap, checked before any embedding (M3b)."""

import pytest
from kit import rejected
from test_store_limits import sections

from citemind.provider import store as store_module

WANT = (413, "too_many_spans", "total")


def test_a_put_over_the_total_is_refused_before_any_embedding(make_store, put_body, counting):
    store = make_store(emb=counting, max_total_spans=3)
    assert store.put("a", put_body(sections(1)))[1] == "applied"  # intro + 1 section
    spent = len(counting.texts)
    version = store.snapshot.index_version
    big = put_body(sections(3))
    assert rejected(lambda: store.put("b", big)) == WANT
    assert rejected(lambda: store.put("b", big, dry_run=True)) == WANT
    assert len(counting.texts) == spent and store.get("b") is None
    assert store.snapshot.index_version == version


def test_replacing_or_superseding_frees_the_old_spans(make_store, put_body):
    store = make_store(max_total_spans=4)
    two = sections(1)
    assert store.put("a", put_body(two))[1] == "applied"
    assert store.put("b", put_body(two))[1] == "applied"  # 4 spans: full
    assert rejected(lambda: store.put("c", put_body(two))) == WANT
    again = put_body(two + "More.\n", revision=2)
    assert store.put("a", again)[1] == "applied"  # its own old spans do not count twice
    assert store.put("c", put_body(two, supersedes=["a", "b"]))[1] == "applied"


def test_a_corpus_over_the_total_refuses_to_start(tmp_path, embedder, write_docs, doc, counting):
    corpus = write_docs({f"d{i}.md": doc(f"T{i}", "Body.") for i in range(3)})
    store = store_module.DocumentStore(tmp_path / "ing", counting, corpus, max_total_spans=2)
    with pytest.raises(ValueError, match="max_total_spans"):
        store.start()
    assert counting.texts == []
    store.close()

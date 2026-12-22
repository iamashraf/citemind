"""First start: the corpus becomes the store. A superseded old edition stays withdrawn."""

import pytest
from kit import found, rejected

from citemind.provider import store as store_module


def test_a_second_process_cannot_take_the_dir(make_store, tmp_path, embedder):
    make_store()
    with pytest.raises(ValueError, match="in use"):
        store_module.DocumentStore(tmp_path / "ingest", embedder).start()


def test_a_seeded_old_edition_is_never_served_as_current(make_store, embedder, write_docs, doc):
    old = doc("Fees", "Late fee.", extra="superseded_by: new\n")
    corpus = write_docs({"old.md": old, "new.md": doc("Fees", "Late fee.")})
    store = make_store(seed=corpus)
    assert found(store, embedder, "late fee") == ["new"]
    store.close()
    assert found(make_store(seed=corpus), embedder, "late fee") == ["new"]


def test_m2_a_put_cannot_make_a_seeded_old_edition_current(
    make_store, embedder, write_docs, doc, put_body
):
    """The review probe: PUT old at revision 2 used to drop the flag and serve both editions."""
    old = doc("Fees", "Late fee.", extra="superseded_by: new\n")
    corpus = write_docs({"old.md": old, "new.md": doc("Fees", "Late fee.")})
    store = make_store(seed=corpus)
    tomb = store.get("old")
    assert tomb["state"] == "withdrawn"
    assert tomb["withdrawn_index_version"] == store.snapshot.index_version
    for revision in (1, 2, 9):
        late = put_body("# Fees\n\nLate fee.\n", revision=revision)
        assert rejected(lambda late=late: store.put("old", late))[:2] == (409, "withdrawn")
    assert found(store, embedder, "late fee") == ["new"]
    store.close()
    again = make_store(seed=corpus)  # still withdrawn after a restart
    assert again.get("old")["state"] == "withdrawn"
    assert found(again, embedder, "late fee") == ["new"]


def test_first_start_seeds_from_the_corpus_and_a_corpus_id_can_be_withdrawn(
    make_store, embedder, write_docs, doc
):
    corpus = write_docs({"cards/fees.md": doc("Fees", "Late fee."), "faq.md": doc("Faq", "Hi.")})
    store = make_store(seed=corpus)
    assert {d["id"] for d in store.list()[0]} == {"cards/fees", "faq"}
    assert found(store, embedder, "late fee")[0] == "cards/fees"
    store.withdraw("cards/fees")
    assert found(store, embedder, "late fee") == ["faq"]
    assert (corpus / "cards/fees.md").exists()  # the corpus is only read
    store.close()
    assert make_store(seed=corpus).get("cards/fees")["state"] == "withdrawn"  # not seeded twice


def test_m9_a_seeded_id_takes_the_first_host_put_and_can_be_superseded(
    make_store, embedder, write_docs, doc, put_body
):
    corpus = write_docs({"cards/fees.md": doc("Fees", "Late fee."), "faq.md": doc("Faq", "Hi.")})
    store = make_store(seed=corpus)
    assert store.get("faq")["revision"] == 0
    assert store.put("faq", put_body("# Faq\n\nHello.\n"))[1] == "applied"  # revision 1
    state, _ = store.put("fees-2026", put_body(supersedes=["cards/fees"]))
    assert store.get("cards/fees")["state"] == "withdrawn" and state["state"] == "indexed"
    assert found(store, embedder, "late payment fee")[0] == "fees-2026"
    assert "cards/fees" not in found(store, embedder, "late fee")


def test_m8_a_missing_corpus_dir_is_refused_and_reserved_names_are_not_served(
    make_store, tmp_path, embedder, write_docs, doc
):
    with pytest.raises(ValueError, match="corpus.path"):
        make_store(name="missing", seed=tmp_path / "nowhere")
    corpus = write_docs({"README.md": doc("Readme", "Hi."), "cards/Index.md": doc("I", "Hi."),
                         "faq.md": doc("Faq", "Hi.")})  # fmt: skip
    store = make_store(seed=corpus)
    assert [d["id"] for d in store.list()[0]] == ["faq"]
    assert ("README", "reserved_name") in store.snapshot.skipped

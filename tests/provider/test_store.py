"""The store through the conformance rows I2 to I8 and the write rules."""

import hashlib
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from citemind.provider import store as store_module
from citemind.provider.ingest_record import Rejected, record_sha256
from citemind.provider.server.retriever import SnapshotRetriever

ALL = frozenset({"public", "verified"})
FEE = "# Card fees\n\nThe late payment fee is £12.\n"
LOAN = "# Loan terms\n\nThe loan rate is fixed for five years.\n"
BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def found(store, embedder, query="late payment fee", labels=ALL) -> list[str]:
    ret = SnapshotRetriever(store.snapshot, embedder, "citemind")
    return [h.document_id for h in ret.search(query, labels, 5, 1.0)]


def rejected(call) -> tuple[int, str, str | None]:
    with pytest.raises(Rejected) as err:
        call()
    return err.value.status, err.value.error, err.value.field


def blob_text(store) -> str:
    return "".join(p.read_text() for p in store.disk.blobs.iterdir())


def test_i2_record_hash_matches_the_conformance_vector():
    record = {
        "id": "fees-cards-2026", "text": FEE, "labels": ["public", "verified"],
        "effective_date": "2026-01-01", "tags": [], "approved_by": "", "source": "",
        "supersedes": [],
    }  # fmt: skip
    assert record_sha256(record) == (
        "2e758a3ab774073243b06a686ee5c2896fb6abfb15634525bbf5a906e7aac1cb"
    )


def test_put_applies_and_becomes_searchable(make_store, embedder, put_body):
    store = make_store()
    before = store.snapshot.index_version
    state, result = store.put("fees", put_body())
    assert result == "applied" and state["state"] == "indexed" and state["revision"] == 1
    assert state["applied_index_version"] == state["index_version"] != before
    assert store.snapshot.index_version == state["index_version"]
    assert found(store, embedder) == ["fees"]
    assert "text" not in state


def test_i2_exact_repeat_is_a_noop_that_neither_embeds_nor_changes_the_version(
    make_store, embedder, put_body, counting
):
    store = make_store(emb=counting)
    emb = counting
    first, _ = store.put("fees", put_body())
    seen = len(emb.texts)
    again, result = store.put("fees", put_body())
    assert result == "noop" and again == first and len(emb.texts) == seen


def test_i2_revision_rules(make_store, embedder, put_body):
    store = make_store()
    store.put("fees", put_body(revision=3))
    assert rejected(lambda: store.put("fees", put_body(revision=2)))[:2] == (409, "stale_revision")
    other = put_body(text="# Card fees\n\nThe fee is £15.\n", revision=3)
    assert rejected(lambda: store.put("fees", other))[:2] == (409, "revision_conflict")
    relabel = put_body(revision=3, labels=["public"])  # same text, other labels: not a noop
    assert rejected(lambda: store.put("fees", relabel))[:2] == (409, "revision_conflict")
    _, result = store.put("fees", other | {"revision": 4})
    assert result == "applied" and found(store, embedder, "fee 15") == ["fees"]
    assert "£12" not in blob_text(store)  # the replaced text is gone from disk


def test_i3_withdraw_is_final_idempotent_and_immediate(make_store, embedder, put_body):
    store = make_store()
    store.put("fees", put_body())
    live = store.snapshot.index_version
    state, result = store.withdraw("fees")
    assert (result, state["state"]) == ("applied", "withdrawn")
    assert state["withdrawn_index_version"] == store.snapshot.index_version != live
    assert found(store, embedder) == []
    again, result = store.withdraw("fees")
    assert result == "noop" and again == state
    for revision in (1, 2, 99):  # a late retry can never resurrect it
        late = put_body(revision=revision)
        assert rejected(lambda late=late: store.put("fees", late))[:2] == (409, "withdrawn")
    assert "£12" not in blob_text(store)


def test_i3_unknown_id_gets_a_tombstone_and_unrouted_lets_the_id_return(
    make_store, embedder, put_body
):
    store = make_store()
    assert store.withdraw("never-seen")[0]["state"] == "withdrawn"
    assert rejected(lambda: store.put("never-seen", put_body()))[1] == "withdrawn"
    store.put("fees", put_body())
    assert store.withdraw("fees", "unrouted")[0]["state"] == "unrouted"
    assert store.get("fees") is None and found(store, embedder) == []
    assert store.put("fees", put_body())[1] == "applied"


def test_withdraw_never_checks_a_revision_and_needs_no_embedder(make_store, put_body):
    store = make_store()
    store.put("fees", put_body(revision=7))
    store.embedder = None  # a delete embeds nothing
    assert store.withdraw("fees")[0]["state"] == "withdrawn"


def test_i4_an_edition_is_one_swap(make_store, embedder, put_body):
    store = make_store()
    store.put("fees-2025", put_body(text="# Card fees\n\nThe fee was £10.\n"))
    before = store.snapshot.index_version
    state, _ = store.put("fees-2026", put_body(supersedes=["fees-2025"]))
    assert store.snapshot.index_version == state["index_version"] != before
    assert store.get("fees-2025")["state"] == "withdrawn"
    assert found(store, embedder, "fee") == ["fees-2026"]
    assert store.put("fees-2026", put_body(supersedes=["fees-2025"]))[1] == "noop"
    first = store.get("fees-2025")["withdrawn_at"]
    store.put("fees-2027", put_body(supersedes=["fees-2025"]))  # already withdrawn: kept as is
    assert store.get("fees-2025")["withdrawn_at"] == first


@pytest.mark.parametrize("bad", ["fees-2026", "Bad_Id", "../x"])
def test_i4_bad_supersedes_changes_nothing(make_store, put_body, bad):
    store = make_store()
    version = store.snapshot.index_version
    want = (422, "invalid", "supersedes")
    assert rejected(lambda: store.put("fees-2026", put_body(supersedes=[bad]))) == want
    assert store.snapshot.index_version == version and store.get("fees-2026") is None


@pytest.mark.parametrize(
    ("doc_id", "text", "over", "want"),
    [
        ("Bad_Id", None, {}, (422, "invalid", "id")),
        ("index", None, {}, (422, "invalid", "id")),
        ("a" * 42, None, {}, (422, "invalid", "id")),
        ("fees", "no title\n\npara\n", {}, (422, "invalid", "text")),
        ("fees", "# T\nno blank line\n", {}, (422, "invalid", "text")),
        ("fees", "---\na: b\n---\n# T\n\np\n", {}, (422, "invalid", "text")),
        ("fees", "# T\n\np\n\n# Related\n\nx\n", {}, (422, "invalid", "text")),
        ("fees", "# T\r\n\r\np\r\n", {}, (422, "invalid", "text")),
        ("fees", "# T\n\np\nq\r\n", {}, (422, "invalid", "text")),
        ("fees", BOM + "# T\n\np\n", {}, (422, "invalid", "text")),
        ("fees", "# T\n\np" + chr(0xD800), {"content_sha256": "0" * 64}, (422, "invalid", "text")),
        ("fees", None, {"content_sha256": "0" * 64}, (422, "sha_mismatch", "content_sha256")),
        ("fees", None, {"effective_date": "2026-W01-1"}, (422, "invalid", "effective_date")),
        ("fees", None, {"effective_date": "2099-01-01"}, (422, "invalid", "effective_date")),
        ("fees", None, {"effective_date": "2026-02-30"}, (422, "invalid", "effective_date")),
        ("fees", None, {"labels": []}, (422, "invalid", "labels")),
        ("fees", None, {"labels": [" public"]}, (422, "invalid", "labels")),
        ("fees", None, {"revision": 0}, (422, "invalid", "revision")),
        ("fees", None, {"tags": ["a b"]}, (422, "invalid", "tags")),
    ],
)  # fmt: skip
def test_i5_refusals(make_store, put_body, doc_id, text, over, want):
    store = make_store()
    body = put_body(text, **over) if text and "content_sha256" not in over else put_body(**over)
    if text and "content_sha256" in over:
        body["text"] = text
    assert rejected(lambda: store.put(doc_id, body)) == want
    assert store.get(doc_id) is None


def test_i5_effective_date_may_be_a_day_ahead_not_two(make_store, put_body):
    store = make_store()
    day = datetime.now(UTC).date()
    assert store.put("fees", put_body(effective_date=str(day + timedelta(days=1))))[1] == "applied"
    two = str(day + timedelta(days=2))
    assert rejected(lambda: store.put("loans", put_body(effective_date=two)))[2] == "effective_date"


def test_i5_size_limits(make_store, put_body):
    store = make_store(max_document_bytes=60, max_documents=2)
    at_limit = "# T\n\n" + "a" * 54 + "\n"
    assert len(at_limit.encode()) == 60
    assert store.put("a", put_body(at_limit))[1] == "applied"
    over = at_limit + "a"
    assert rejected(lambda: store.put("b", put_body(over)))[:3] == (413, "too_large", "text")
    store.put("c", put_body("# T\n\nshort\n"))
    want = (413, "too_large", "documents")
    assert rejected(lambda: store.put("d", put_body("# T\n\nshort\n"))) == want
    assert store.put("a", put_body(at_limit, revision=2, labels=["public"]))[1] == "applied"


def test_i5_dry_run_checks_everything_and_stores_nothing(make_store, put_body, counting):
    store = make_store(emb=counting)
    emb = counting
    seen, version = len(emb.texts), store.snapshot.index_version
    state, result = store.put("fees", put_body(), dry_run=True)
    assert result == "valid" and state["record_sha256"] and state["content_sha256"]
    assert store.get("fees") is None and store.snapshot.index_version == version
    assert len(emb.texts) == seen
    assert rejected(lambda: store.put("fees", put_body(labels=[]), dry_run=True))[2] == "labels"


def test_i6_labels_and_visibility(make_store, embedder, put_body):
    store = make_store(allowed_labels=frozenset({"public", "verified"}))
    want = (403, "label_not_allowed", "labels")
    assert rejected(lambda: store.put("fees", put_body(labels=["secret"]))) == want
    store.put("fees", put_body(labels=["public", "verified"]))
    assert found(store, embedder, labels=frozenset({"public"})) == []  # all labels are needed
    assert found(store, embedder, labels=ALL | {"x"}) == ["fees"]


def test_i8_list_never_holds_text_and_pages(make_store, put_body, monkeypatch):
    monkeypatch.setattr(store_module, "PAGE", 2)
    store = make_store()
    for name in ("a-doc", "b-doc", "c-doc", "d-doc", "e-doc"):
        store.put(name, put_body(f"# {name}\n\nBody of {name}.\n"))
    store.withdraw("c-doc")
    page, nxt = store.list()
    assert [d["id"] for d in page] == ["a-doc", "b-doc"] and nxt == "b-doc"
    rest, nxt = store.list(cursor="d-doc")
    assert [d["id"] for d in rest] == ["e-doc"] and nxt is None
    assert [d["id"] for d in store.list(state="withdrawn")[0]] == ["c-doc"]
    assert all("text" not in d and "Body" not in str(d) for d in page + rest)
    entry = store.get("a-doc")
    assert {"content_sha256", "record_sha256", "labels", "supersedes", "updated_at"} <= set(entry)
    future = datetime.now(UTC) + timedelta(hours=1)
    assert store.list(since=future)[0] == []
    assert len(store.list(since=future - timedelta(hours=2))[0]) == 2


def test_embed_failure_is_503_and_leaves_the_live_snapshot(make_store, embedder, put_body):
    store = make_store()
    store.put("fees", put_body())
    version = store.snapshot.index_version

    def down(texts, timeout=None):
        raise httpx.ConnectError("down")

    store.embedder = type("Down", (), {"model": embedder.model, "embed": staticmethod(down)})()
    assert rejected(lambda: store.put("loans", put_body(LOAN)))[:2] == (503, "unavailable")
    assert store.snapshot.index_version == version and store.get("loans") is None
    store.embedder = embedder
    assert store.put("loans", put_body(LOAN))[1] == "applied"


def test_unchanged_spans_reuse_their_vectors(make_store, put_body, counting):
    store = make_store(emb=counting)
    emb = counting
    text = "# Fees\n\nIntro.\n\n## Late\n\nLate fee is 12.\n\n## Cash\n\nCash fee is 3.\n"
    store.put("fees", put_body(text))
    emb.texts.clear()
    store.put("fees", put_body(text.replace("is 3", "is 4"), revision=2))
    assert len(emb.texts) == 1 and "Cash fee is 4" in emb.texts[0]


def test_restart_serves_the_same_corpus_and_keeps_tombstones(make_store, embedder, put_body):
    store = make_store()
    store.put("fees", put_body())
    store.put("loans", put_body(LOAN))
    store.withdraw("loans")
    version, listing = store.snapshot.index_version, store.list()[0]
    store.close()
    again = make_store()
    assert again.snapshot.index_version == version and again.list()[0] == listing
    assert rejected(lambda: again.put("loans", put_body(LOAN)))[1] == "withdrawn"
    assert found(again, embedder) == ["fees"]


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


def test_dry_run_of_an_exact_repeat_is_still_valid_and_conflicts_still_fire(make_store, put_body):
    store = make_store()
    store.put("fees", put_body())
    assert store.put("fees", put_body(), dry_run=True)[1] == "valid"
    other = put_body(labels=["public"])
    assert rejected(lambda: store.put("fees", other, dry_run=True))[1] == "revision_conflict"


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

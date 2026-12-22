"""One PUT cannot take unbounded work (M3), unbounded tombstones (m5), or tear a read (m1, m2)."""

import threading
import time

from kit import ALL, found, rejected, tree

from citemind.provider import store as store_module
from citemind.provider.server.retriever import SnapshotRetriever


def sections(n: int) -> str:
    return "# Doc\n\nIntro.\n\n" + "".join(f"## h{i}\n\nbody {i}\n\n" for i in range(n))


def test_m3_too_many_spans_is_refused_before_any_embedding(make_store, put_body, counting):
    store = make_store(emb=counting, max_document_bytes=1024)  # at most 2 spans
    assert store.max_spans == 2
    big = put_body(sections(3))
    want = (413, "too_many_spans", "text")
    assert rejected(lambda: store.put("big", big)) == want
    assert rejected(lambda: store.put("big", big, dry_run=True)) == want
    assert counting.texts == [] and store.get("big") is None
    version, before = store.snapshot.index_version, tree(store)
    assert rejected(lambda: store.put("big", big, dry_run=True)) == want
    assert store.snapshot.index_version == version and tree(store) == before
    assert store.put("ok", put_body(sections(1)))[1] == "applied"


class Slow:
    model = "fake-bag"

    def __init__(self, inner, delay):
        self.inner, self.delay, self.calls = inner, delay, 0

    def embed(self, texts, timeout=None):
        self.calls += 1
        time.sleep(self.delay)
        return self.inner.embed(texts, timeout)


def test_m3_one_put_has_one_embed_deadline_not_one_per_batch(
    make_store, embedder, put_body, monkeypatch
):
    monkeypatch.setattr(store_module, "EMBED_TIMEOUT_S", 0.15)
    slow = Slow(embedder, 0.1)
    store = make_store(emb=slow)
    start = time.monotonic()
    assert rejected(lambda: store.put("big", put_body(sections(100))))[:2] == (503, "unavailable")
    assert slow.calls == 2 and time.monotonic() - start < 0.5  # 4 batches were needed
    assert store.get("big") is None


class Gated:
    """Blocks only the embed of a document, never a query."""

    model = "fake-bag"

    def __init__(self, inner):
        self.inner, self.entered, self.gate = inner, threading.Event(), threading.Event()

    def embed(self, texts, timeout=None):
        if any(t.startswith("Card fees") for t in texts):
            self.entered.set()
            self.gate.wait(5)
        return self.inner.embed(texts, timeout)


def test_m3_write_embeds_have_their_own_slots_and_never_hold_up_ground(
    make_store, embedder, put_body, monkeypatch
):
    monkeypatch.setattr(store_module, "WRITE_EMBEDS", 1)
    gated = Gated(embedder)
    store = make_store(emb=gated)
    store.put("loans", put_body("# Loan terms\n\nThe loan rate is fixed.\n"))
    first = threading.Thread(target=lambda: store.put("fees", put_body()))
    first.start()
    assert gated.entered.wait(5)
    second = put_body("# Card fees\n\nAnother fee text.\n")
    assert rejected(lambda: store.put("fees-2", second))[:2] == (503, "busy")  # write slots full
    ground = SnapshotRetriever(store.snapshot, gated, "citemind")  # the query embeds at once
    assert [h.document_id for h in ground.search("loan rate", ALL, 5, 1.0)] == ["loans"]
    gated.gate.set()
    first.join(5)
    assert found(store, embedder)[0] == "fees"


def test_m5_tombstones_are_capped(make_store):
    store = make_store(max_documents=1)  # 10 tombstones
    for i in range(10):
        store.withdraw(f"gone-{i}")
    assert rejected(lambda: store.withdraw("gone-10")) == (413, "too_large", "documents")
    assert store.withdraw("gone-3")[1] == "noop"  # a repeat is still fine


def test_m1_a_failing_on_change_is_503_and_the_repeat_publishes(make_store, put_body):
    store = make_store()
    seen, fail = [], [True]

    def on_change(snap):
        if fail:
            raise RuntimeError("retriever")
        seen.append(snap)

    store.on_change = on_change
    assert rejected(lambda: store.put("fees", put_body()))[:2] == (503, "unavailable")
    assert store.get("fees")["state"] == "indexed" and seen == []  # committed
    fail.clear()
    assert store.put("fees", put_body())[1] == "noop"  # the repeat hands it over
    assert seen == [store.snapshot]


def test_m2_a_read_pairs_the_manifest_with_its_own_index_version(make_store, put_body):
    store = make_store()
    state, _ = store.put("fees", put_body())
    assert state["applied_index_version"] == state["index_version"]
    assert store.get("fees")["index_version"] == store.list()[0][0]["index_version"]


def test_m6_updated_at_keeps_microseconds(make_store, put_body):
    store = make_store()
    stamp = store.put("fees", put_body())[0]["updated_at"]
    assert "." in stamp.split("+")[0]

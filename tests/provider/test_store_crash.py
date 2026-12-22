"""Kills, failures and concurrency: the live snapshot is always one whole revision."""

import hashlib
import subprocess
import sys
import threading
import time

import pytest

from citemind.provider.ingest_record import Rejected
from citemind.provider.server.retriever import SnapshotRetriever

ALL = frozenset({"public", "verified"})
OLD = "# Card fees\n\nThe late payment fee is £12.\n"
NEW = "# Card fees\n\nThe late payment fee is £15.\n"

# A real kill: os._exit at one step of the write, in another process. No except or finally runs.
CHILD = """
import hashlib, os, re, sys, zlib
from pathlib import Path
from citemind.provider.store import DocumentStore

class Bag:
    model = "fake-bag"
    def embed(self, texts, timeout=None):
        out = []
        for t in texts:
            v = [0.01] * 64
            for w in re.findall(r"\\w+", t.lower()):
                v[zlib.crc32(w.encode()) % 64] += 1.0
            out.append(v)
        return out

root, step, op = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
store = DocumentStore(root, Bag())
store.start()
store.checkpoint = lambda name: os._exit(9) if name == step else None
text = sys.argv[4]
if op == "put":
    body = {"text": text, "labels": ["public", "verified"], "effective_date": "2026-01-01",
            "content_sha256": hashlib.sha256(text.encode()).hexdigest(), "revision": 2}
    store.put("fees", body)
else:
    store.withdraw("fees")
os._exit(0)
"""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def kill_at(root, step: str, op: str, text: str = NEW) -> None:
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", CHILD, str(root), step, op, text],
        capture_output=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 9, done.stderr.decode()[-500:]


def texts(store) -> list[str]:
    return [s.text for s in store.snapshot.spans]


@pytest.fixture
def seeded(make_store, put_body, tmp_path):
    store = make_store()
    store.put("fees", put_body(OLD))
    version = store.snapshot.index_version
    store.close()
    return tmp_path / "ingest", version


@pytest.mark.parametrize("step", ["blob", "manifest"])
def test_a_kill_before_the_commit_leaves_the_old_snapshot(seeded, make_store, put_body, step):
    root, version = seeded
    kill_at(root, step, "put")
    store = make_store()
    assert store.snapshot.index_version == version and texts(store) == [OLD.rstrip()]
    assert store.get("fees")["revision"] == 1
    assert not (root / "manifest.tmp").exists()
    assert len(list((root / "blobs").iterdir())) == 1  # the half-stored blob was swept
    assert store.put("fees", put_body(NEW, revision=2))[1] == "applied"  # the retry applies


@pytest.mark.parametrize("step", ["commit", "swap"])
def test_a_kill_after_the_commit_serves_the_new_revision(seeded, make_store, put_body, step):
    root, version = seeded
    kill_at(root, step, "put")
    store = make_store()
    assert store.snapshot.index_version != version and texts(store) == [NEW.rstrip()]
    assert store.get("fees")["revision"] == 2
    assert store.put("fees", put_body(NEW, revision=2))[1] == "noop"  # the retry is a no-op
    assert len(list((root / "blobs").iterdir())) == 1  # the old text is gone


@pytest.mark.parametrize(("step", "withdrawn"), [("manifest", False), ("commit", True)])
def test_a_kill_during_a_withdraw_is_all_or_nothing(seeded, make_store, step, withdrawn):
    root, version = seeded
    kill_at(root, step, "delete")
    store = make_store()
    assert (store.get("fees")["state"] == "withdrawn") is withdrawn
    assert (texts(store) == []) is withdrawn
    assert (store.snapshot.index_version == version) is not withdrawn


def test_a_disk_error_before_the_commit_is_503_and_changes_nothing(make_store, put_body, tmp_path):
    store = make_store()
    store.put("fees", put_body(OLD))
    version = store.snapshot.index_version

    def full(step):
        if step == "manifest":
            raise OSError("disk full")

    store.checkpoint = full
    with pytest.raises(Rejected) as err:
        store.put("fees", put_body(NEW, revision=2))
    assert (err.value.status, err.value.error) == (503, "unavailable")
    assert store.snapshot.index_version == version and texts(store) == [OLD.rstrip()]
    assert len(list((tmp_path / "ingest" / "blobs").iterdir())) == 1
    store.checkpoint = lambda step: None
    assert store.put("fees", put_body(NEW, revision=2))[1] == "applied"


def test_concurrent_puts_are_serialised(make_store, put_body):
    store = make_store()
    active, worst, lock = 0, 0, threading.Lock()

    def step(name):
        nonlocal active, worst
        with lock:
            if name == "blob":
                active += 1
                worst = max(worst, active)
            elif name == "swap":
                active -= 1
        if name == "blob":
            time.sleep(0.02)  # a window in which a second writer would overlap

    store.checkpoint = step
    names = [f"doc-{i}" for i in range(8)]
    threads = [
        threading.Thread(target=store.put, args=(n, put_body(f"# {n}\n\nBody {n}.\n")))
        for n in names
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert worst == 1
    assert [d["id"] for d in store.list()[0]] == names
    assert len({s.doc_id for s in store.snapshot.spans}) == 8


def test_two_puts_of_one_revision_apply_once(make_store, put_body):
    store = make_store()
    results = []

    def go(text):
        try:
            results.append(store.put("fees", put_body(text))[1])
        except Rejected as err:
            results.append(err.error)

    threads = [threading.Thread(target=go, args=(t,)) for t in (OLD, NEW)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(results) == ["applied", "revision_conflict"]


def test_a_read_during_a_write_sees_the_old_snapshot_then_the_new(make_store, embedder, put_body):
    store = make_store()
    store.put("fees", put_body(OLD))
    live = {"r": SnapshotRetriever(store.snapshot, embedder, "citemind")}
    store.on_change = lambda snap: live.update(r=SnapshotRetriever(snap, embedder, "citemind"))
    paused, resume = threading.Event(), threading.Event()

    def hold(step):
        if step == "manifest":  # the new blob is stored, nothing is committed
            paused.set()
            resume.wait(5)

    store.checkpoint = hold
    writer = threading.Thread(target=store.put, args=("fees", put_body(NEW, revision=2)))
    writer.start()
    assert paused.wait(5)
    during = live["r"]
    hits = during.search("late payment fee", ALL, 3, 1.0)
    assert [h.text for h in hits] == [OLD.rstrip()] and during.index_version
    resume.set()
    writer.join(5)
    after = live["r"].search("late payment fee", ALL, 3, 1.0)
    assert [h.text for h in after] == [NEW.rstrip()]
    assert live["r"].index_version != during.index_version
    assert during.search("late payment fee", ALL, 3, 1.0) == hits  # a held view never changes


def test_a_writer_that_waits_too_long_gets_503_busy(make_store, put_body):
    store = make_store()
    store.wait = 0.05
    paused, resume = threading.Event(), threading.Event()

    def hold(step):
        if step == "blob":
            paused.set()
            resume.wait(5)

    store.checkpoint = hold
    first = threading.Thread(target=store.put, args=("fees", put_body(OLD)))
    first.start()
    assert paused.wait(5)
    with pytest.raises(Rejected) as err:
        store.put("loans", put_body("# Loans\n\nRate is fixed.\n"))
    assert (err.value.status, err.value.error) == (503, "busy")
    resume.set()
    first.join(5)

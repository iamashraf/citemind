"""Purge (contract rev 8) at the store: a journaled destroy of a withdrawn or superseded edition.

Neutral documents: three editions of a restart runbook, chained by retain PUTs.
"""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from kit import ALL, rejected, tree

from citemind.provider import purge, purge_ledger
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.snapshot import embed_texts
from citemind.provider.vector_cache import CachedEmbedder

CANARY = "zephyr-kestrel"
V1 = f"# Restart runbook\n\nStop the queue worker, then flush the {CANARY} buffer before restart.\n"
V2 = "# Restart runbook\n\nDrain the queue worker and wait for the health check before restart.\n"
V3 = "# Restart runbook\n\nUse the rolling restart script: it drains and checks each node.\n"
STEPS = ["ledger", "manifest", "commit", "swap", "blob", "vectors", "done"]


@pytest.fixture
def cached(tmp_path, embedder):
    return lambda: CachedEmbedder(embedder, tmp_path / "ingest" / "vectors.npz")


@pytest.fixture
def chain(make_store, cached, put_body):
    """runbook-v1, v2, v3: each a retain PUT superseding the ones before; v3 is current."""

    def make():
        store = make_store(emb=cached())
        store.put("runbook-v1", put_body(V1, effective_date="2026-01-01"))
        retain = {"keep_superseded": True}
        store.put(
            "runbook-v2",
            put_body(V2, effective_date="2026-02-01", supersedes=["runbook-v1"], **retain),
        )
        both = ["runbook-v1", "runbook-v2"]
        store.put(
            "runbook-v3", put_body(V3, effective_date="2026-03-01", supersedes=both, **retain)
        )
        store.embedder.save()
        return store

    return make


def request(store, doc_id, rid="pr-0001-aa", **over) -> dict:
    sha = (store.get(doc_id) or {}).get("record_sha256", purge_ledger.NO_RECORD)
    body = {"purge_request_id": rid, "expected_record_sha256": sha, "reason": "retention",
            "dry_run": False, "audit_id": "aud-1", "approved_by": "owner-1"} | over  # fmt: skip
    return purge_ledger.parse(body)


def do(store, doc_id, **over):
    return purge.run(store, doc_id, request(store, doc_id, **over))


def canary(store, embedder, **view) -> bool:
    ret = SnapshotRetriever(store.snapshot, embedder, "citemind")
    return any(CANARY in h.text for h in ret.search(CANARY, ALL, 10, 1.0, **view))


def keys_of(store, doc_id) -> set[str]:
    cache = store.embedder
    return {
        cache.key(t) for t in embed_texts(s for s in store.snapshot.spans if s.doc_id == doc_id)
    }


def stored_keys(root) -> set[str]:
    with np.load(root / "vectors.npz", allow_pickle=False) as data:
        return set(data["keys"].tolist())


def assert_purged(store, embedder, purged_keys) -> None:
    """Never served in any view, no blob, no vector of its text left in vectors.npz."""
    root = store.disk.root
    assert store.get("runbook-v1")["purged"] is True
    assert "runbook-v1" not in {s.doc_id for s in store.snapshot.spans}
    for view in ({}, {"include_superseded": True}, {"as_of": "2026-01-15"}):
        assert not canary(store, embedder, **view)
    named = {
        e["blob"] for e in json.loads((root / "manifest.json").read_text()).values() if "blob" in e
    }
    assert {p.name for p in (root / "blobs").iterdir()} == named
    live = {store.embedder.key(t) for t in embed_texts(store.snapshot.spans)}
    held = stored_keys(root)
    assert not held & purged_keys and held <= live  # the orphan scan: only live text has a vector


def test_a_dry_run_counts_and_changes_nothing(chain, embedder):
    store = chain()
    before, version = tree(store), store.snapshot.index_version
    reply, counts, result = do(store, "runbook-v1", dry_run=True)
    assert result == "valid" and tree(store) == before and store.snapshot.index_version == version
    assert reply["state"] == "superseded" and reply["editions"] == ["runbook-v1"]
    arts = {a["store"]: a["count"] for a in reply["artifacts"]}
    assert arts["index"] >= 1 and arts["text"] == 1 and arts["vectors"] >= arts["index"]
    assert arts["derived"] == arts["vectors"] - arts["index"]
    assert reply["caches"] == [{"store": "query_cache", "count": len(keys_of(store, "runbook-v1"))}]
    assert reply["backup_retention_days"] == 0
    assert canary(store, embedder, include_superseded=True)


def test_a_purge_erases_every_store_and_moves_the_index_version_once(chain, embedder):
    store = chain()
    assert canary(store, embedder, include_superseded=True) and canary(
        store, embedder, as_of="2026-01-15"
    )
    assert not canary(store, embedder)  # superseded: out of the default view already
    purged_keys, version = keys_of(store, "runbook-v1"), store.snapshot.index_version
    reply, _, result = do(store, "runbook-v1")
    assert result == "applied" and reply["index_version"] == store.snapshot.index_version != version
    assert set(reply["stores"].values()) == {"erased"} and reply["backups_expire_on"] is None
    assert reply["purge_id"].startswith("pg-") and reply["purge_request_id"] == "pr-0001-aa"
    assert_purged(store, embedder, purged_keys)
    entry = json.loads((store.disk.root / "manifest.json").read_text())["runbook-v1"]
    assert not {"blob", "labels", "tags", "content_sha256", "record_sha256"} & set(entry)
    assert entry["state"] == "withdrawn" and entry["purge_id"] == reply["purge_id"]
    again, _, result = do(store, "runbook-v1")
    assert (again, result) == (reply, "noop") and store.snapshot.index_version == reply[
        "index_version"
    ]


def test_a_retry_with_another_body_is_a_conflict(chain):
    store = chain()
    receipt = do(store, "runbook-v1")[0]
    assert rejected(lambda: do(store, "runbook-v1", reason="legal")) == (
        409,
        "purge_conflict",
        None,
    )
    assert rejected(lambda: do(store, "runbook-v2")) == (409, "purge_conflict", None)  # same rid
    assert do(store, "runbook-v1", rid="pr-0002-bb")[0] == receipt  # purged for good: its receipt


def test_a_wrong_sha_or_a_current_edition_is_refused(chain):
    store = chain()
    before = tree(store)
    bad = "f" * 64
    assert rejected(lambda: do(store, "runbook-v1", expected_record_sha256=bad)) == (
        409,
        "sha_mismatch",
        None,
    )
    assert rejected(lambda: do(store, "runbook-v3")) == (409, "current_edition", None)
    assert tree(store) == before


def test_a_withdrawn_document_is_checked_against_its_last_record_sha(make_store, put_body):
    store = make_store()
    store.put("notes", put_body(V2))
    sha = store.get("notes")["record_sha256"]
    store.withdraw("notes")
    assert store.get("notes")["record_sha256"] == sha  # the tombstone keeps it for this check
    reply = do(store, "notes")[0]
    assert store.get("notes")["purged"] and "record_sha256" not in store.get("notes")
    assert reply["index_version"] == store.snapshot.index_version  # no span left to change it


def test_an_unknown_id_gets_a_tombstone_and_a_late_put_is_409_purged(make_store, put_body):
    store = make_store()
    assert (
        rejected(lambda: do(store, "ghost", expected_record_sha256="1" * 64))[1] == "sha_mismatch"
    )
    reply, _, result = do(store, "ghost")
    assert result == "applied" and store.get("ghost")["purged"]
    assert rejected(lambda: store.put("ghost", put_body(V1))) == (409, "purged", None)
    assert rejected(lambda: store.put("ghost", {})) == (409, "purged", None)  # whatever the content
    assert store.withdraw("ghost")[1] == "noop"


def test_tombstones_over_the_cap_are_413_and_nothing_is_written(make_store):
    store = make_store(max_documents=1)  # 10 tombstones
    for n in range(10):
        do(store, f"gone-{n}", rid=f"pr-gone-{n:04}")
    before = tree(store)
    assert rejected(lambda: do(store, "gone-x", rid="pr-gone-xxxx")) == (
        413,
        "too_large",
        "documents",
    )
    assert tree(store) == before and store.get("gone-x") is None


def test_an_erasure_keeps_no_text_hash(chain):
    store = chain()
    entry = store.get("runbook-v1")
    hashes = (entry["record_sha256"], entry["content_sha256"])
    do(store, "runbook-v1", reason="erasure")
    for path in (store.disk.root / "manifest.json", purge_ledger.path_of(store.disk.root)):
        held = path.read_text()
        assert not any(h in held for h in hashes)


@pytest.mark.parametrize("step", STEPS)
def test_a_kill_at_any_step_is_completed_on_restart(chain, make_store, cached, embedder, step):
    store = chain()
    purged_keys, root = keys_of(store, "runbook-v1"), store.disk.root
    sha = store.get("runbook-v1")["record_sha256"]
    body = {"purge_request_id": "pr-kill-0001", "expected_record_sha256": sha,
            "reason": "erasure", "audit_id": "aud-9", "approved_by": "owner-1"}  # fmt: skip
    store.close()
    kill_at(root, step, body)
    store = make_store(emb=cached())
    assert_purged(store, embedder, purged_keys)
    rec = purge_ledger.load(root)["runbook-v1"]
    assert rec["done"] is True
    reply, _, result = purge.run(store, "runbook-v1", purge_ledger.parse(body))
    assert result == "noop" and reply["purge_id"] == rec["purge_id"]
    assert reply["index_version"] == rec["index_version"] and set(reply["stores"].values()) == {
        "erased"
    }
    assert purge.gone(store, "runbook-v1")["purge_id"] == rec["purge_id"]


def test_a_restore_from_a_backup_is_purged_again(chain, make_store, cached, embedder, tmp_path):
    store = chain()
    root, backup = store.disk.root, tmp_path / "backup"
    purged_keys = keys_of(store, "runbook-v1")
    shutil.copytree(root, backup, ignore=shutil.ignore_patterns(".lock"))
    do(store, "runbook-v1")
    store.close()
    for name in ("manifest.json", "vectors.npz", "blobs"):  # the backup holds no ledger
        shutil.rmtree(root / name) if name == "blobs" else (root / name).unlink()
        (shutil.copytree if name == "blobs" else shutil.copy)(backup / name, root / name)
    assert purged_keys <= stored_keys(root)
    store = make_store(emb=cached())
    assert_purged(store, embedder, purged_keys)


def test_restoring_the_whole_store_dir_cannot_bring_a_purged_edition_back(
    chain, make_store, cached, embedder, tmp_path
):
    store = chain()
    root, backup = store.disk.root, tmp_path / "backup"
    purged_keys = keys_of(store, "runbook-v1")
    shutil.copytree(root, backup, ignore=shutil.ignore_patterns(".lock"))
    do(store, "runbook-v1")
    store.close()
    shutil.rmtree(root)
    shutil.copytree(backup, root)  # the whole dir, as an operator restores it
    assert purged_keys <= stored_keys(root)
    store = make_store(emb=cached())
    assert_purged(store, embedder, purged_keys)


def test_a_ledger_in_the_old_place_is_read_and_moved(chain):
    store = chain()
    do(store, "runbook-v1")
    root, new = store.disk.root, purge_ledger.path_of(store.disk.root)
    shutil.move(new, root / purge_ledger.NAME)
    assert "runbook-v1" in purge_ledger.load(root)
    purge_ledger.save(root, purge_ledger.load(root))
    assert new.exists() and not (root / purge_ledger.NAME).exists()


def test_a_purged_middle_edition_keeps_the_chain_dates_and_links(chain, embedder, put_body):
    store = chain()
    do(store, "runbook-v2")
    v1, v2 = store.get("runbook-v1"), store.get("runbook-v2")
    assert (v1["superseded_by"], v1["valid_until"]) == ("runbook-v2", "2026-02-01")
    assert (v2["effective_date"], v2["superseded_by"], v2["valid_until"]) == (
        "2026-02-01", "runbook-v3", "2026-03-01",
    )  # fmt: skip
    assert canary(store, embedder, as_of="2026-01-15")  # v1 is still in force that day
    ret = SnapshotRetriever(store.snapshot, embedder, "citemind")
    day = ret.search("restart runbook", ALL, 10, 1.0, as_of="2026-02-15")
    assert "runbook-v2" not in {h.document_id for h in day}
    store.withdraw("runbook-v1", "unrouted")  # E17: a route flap, then the restore
    store.put("runbook-v1", put_body(V1, effective_date="2026-01-01"))
    v1 = store.get("runbook-v1")
    assert (v1["superseded_by"], v1["valid_until"]) == ("runbook-v2", "2026-02-01")


def fail_manifest(step):
    if step == "manifest":
        raise OSError("disk full")


def test_a_failed_commit_blocks_puts_and_the_retry_checks_again(
    chain, make_store, cached, put_body
):
    store = chain()
    store.checkpoint = fail_manifest
    assert rejected(lambda: do(store, "runbook-v1")) == (503, "unavailable", None)
    assert not purge_ledger.load(store.disk.root)["runbook-v1"]["done"]  # pending, never committed
    assert "purged" not in store.get("runbook-v1")
    assert rejected(lambda: store.put("runbook-v1", put_body(V1))) == (409, "purged", None)
    store.checkpoint = lambda step: None
    bad = "f" * 64
    assert (
        rejected(lambda: do(store, "runbook-v1", expected_record_sha256=bad))[1] == "sha_mismatch"
    )
    assert "runbook-v1" not in purge_ledger.load(store.disk.root)  # dropped: checked again
    store.checkpoint = fail_manifest
    rejected(lambda: do(store, "runbook-v1"))
    store.checkpoint = lambda step: None
    reply, _, result = do(store, "runbook-v1")
    assert result == "applied" and store.get("runbook-v1")["purged"]
    store.close()
    assert make_store(emb=cached()).get("runbook-v1")["purge_id"] == reply["purge_id"]


def pending_for(store, doc_id: str) -> None:
    """A pending record for doc_id, as a failed purge would leave it while a PUT raced it."""
    store.checkpoint = fail_manifest
    rejected(lambda: do(store, "ghost-0", rid="pr-ghost-0000"))
    store.checkpoint = lambda step: None
    purges = purge_ledger.load(store.disk.root)
    rec = purges.pop("ghost-0") | {"id": doc_id}
    purge_ledger.save(store.disk.root, purges | {doc_id: rec})


def test_a_pending_purge_never_purges_an_edition_that_became_current(make_store, put_body):
    store = make_store()
    store.put("notes", put_body(V2))
    pending_for(store, "notes")
    assert store.put("notes", put_body(V3, revision=2))[1] == "applied"  # current: not blocked
    assert rejected(lambda: do(store, "notes", rid="pr-notes-0001")) == (
        409,
        "current_edition",
        None,
    )
    assert purge_ledger.load(store.disk.root) == {}
    pending_for(store, "notes")
    store.close()
    store = make_store()  # replay drops it, never applies it
    assert store.get("notes")["state"] == "indexed" and "purged" not in store.get("notes")
    assert purge_ledger.load(store.disk.root) == {}


def test_a_dry_run_counts_only_its_own_cache_rows_and_zero_once_purged(chain, embedder):
    store = chain()
    store.embedder.embed(["an orphan text no span holds"])
    reply = do(store, "runbook-v1", dry_run=True)[0]
    assert reply["caches"][0]["count"] == len(keys_of(store, "runbook-v1"))
    do(store, "runbook-v1")
    again = do(store, "runbook-v1", dry_run=True)[0]
    assert again["editions"] == [] and again["state"] == "withdrawn"
    assert {a["count"] for a in again["artifacts"]} == {0} and again["caches"][0]["count"] == 0


def test_replay_over_the_tombstone_cap_warns_and_keeps_every_tombstone(make_store, caplog):
    store = make_store(max_documents=2)
    for n in range(11):
        do(store, f"gone-{n}", rid=f"pr-gone-{n:04}")
    store.close()
    store = make_store(max_documents=1)  # cap 10
    assert all(store.get(f"gone-{n}")["purged"] for n in range(11))
    assert any("over the cap" in r.getMessage() for r in caplog.records)


def test_a_seeded_id_reads_text_hidden_until_its_source_is_deleted(make_store, write_docs, doc):
    old = doc("Runbook", "Old restart steps.", extra="superseded_by: ops/new\n")
    root = write_docs({"corpus/ops/old.md": old, "corpus/ops/new.md": doc("Runbook", "New.")})
    store = make_store(seed=root / "corpus")
    assert "record_sha256" not in store.get("ops/old")  # a seeded tombstone never had one
    reply, seen, _ = do(store, "ops/old", expected_record_sha256="a" * 64)
    assert (
        seen["sha_unchecked"] is True
        and purge_ledger.load(store.disk.root)["ops/old"]["sha_unchecked"]
    )
    assert reply["stores"]["text"] == "hidden"
    (root / "corpus/ops/old.md").unlink()
    assert purge.gone(store, "ops/old")["stores"]["text"] == "erased"


# A real kill: os._exit at one step of the purge, in another process. No except or finally runs.
CHILD = """
import json, os, re, sys, zlib
from pathlib import Path
from citemind.provider import purge, purge_ledger
from citemind.provider.store import DocumentStore
from citemind.provider.vector_cache import CachedEmbedder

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

root, step, body = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
store = DocumentStore(root, CachedEmbedder(Bag(), root / "vectors.npz"))
store.start()
store.checkpoint = lambda name: os._exit(9) if name == step else None
purge.run(store, "runbook-v1", purge_ledger.parse(body))
os._exit(0)
"""


def kill_at(root, step: str, body: dict) -> None:
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", CHILD, str(root), step, json.dumps(body)],
        capture_output=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 9, done.stderr.decode()[-500:]


def test_a_second_request_id_never_completes_a_pending_record(chain):
    store = chain()
    store.checkpoint = fail_manifest
    rejected(lambda: do(store, "runbook-v1", rid="pr-first-0001", approved_by="alice"))
    store.checkpoint = lambda step: None
    assert rejected(lambda: do(store, "runbook-v1", rid="pr-second-001", approved_by="bob"))[1] == (
        "purge_conflict"
    )
    pending = purge_ledger.load(store.disk.root)["runbook-v1"]
    assert (pending["purge_request_id"], pending["approved_by"]) == ("pr-first-0001", "alice")
    reply, _, result = do(store, "runbook-v1", rid="pr-first-0001", approved_by="alice")
    assert result == "applied" and reply["purge_request_id"] == "pr-first-0001"


def test_a_failed_dry_run_keeps_a_pending_record(chain):
    store = chain()
    store.checkpoint = fail_manifest
    rejected(lambda: do(store, "runbook-v1"))
    store.checkpoint = lambda step: None
    bad = "f" * 64
    dry = {"dry_run": True, "expected_record_sha256": bad}
    assert rejected(lambda: do(store, "runbook-v1", rid="pr-dry-00001", **dry))[1] == "sha_mismatch"
    assert "runbook-v1" in purge_ledger.load(store.disk.root)


def test_a_kill_after_a_retried_commit_leaves_the_committed_index_version(chain, put_body):
    store = chain()
    store.checkpoint = fail_manifest
    rejected(lambda: do(store, "runbook-v1"))
    store.checkpoint = lambda step: None
    store.put("other-doc", put_body(V2.replace("Drain", "Restart")))  # the index version moves on

    def killed(step):
        if step == "commit":
            raise SystemExit  # a kill after the manifest rename, before the ledger save

    store.checkpoint = killed
    with pytest.raises(SystemExit):
        do(store, "runbook-v1")
    rec = purge_ledger.load(store.disk.root)["runbook-v1"]
    assert (
        rec["index_version"]
        == json.loads((store.disk.root / "manifest.json").read_text())["runbook-v1"][
            "withdrawn_index_version"
        ]
    )

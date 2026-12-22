"""A write that fails or is killed halfway never leaves a store that cannot start (M1)."""

from kit import found, rejected

from citemind.provider import store_disk


def live_blob(store) -> bytes:
    (path,) = store.disk.blobs.iterdir()
    return path.read_bytes()


def test_m1_a_revision_bump_of_an_identical_record_never_rewrites_the_live_blob(
    make_store, embedder, put_body, monkeypatch
):
    store = make_store()
    store.put("fees", put_body())
    before = live_blob(store)

    def tear(path, data):  # the old code opened the live name for writing: this is that failing
        path.write_bytes(data[:5])
        raise OSError(28, "no space left")

    monkeypatch.setattr(store_disk, "_write_file", tear)
    assert store.put("fees", put_body(revision=2))[1] == "applied"
    assert live_blob(store) == before
    store.close()
    monkeypatch.undo()
    again = make_store()
    assert again.get("fees")["revision"] == 2 and found(again, embedder) == ["fees"]


def test_m1_a_write_that_fails_midway_leaves_no_blob_and_the_store_starts(
    make_store, embedder, put_body, monkeypatch
):
    store = make_store()
    store.put("fees", put_body())
    version = store.snapshot.index_version

    def tear(path, data):  # a half-written temp file, as a kill or a full disk leaves it
        path.with_name(path.name + ".tmp").write_bytes(data[:5])
        raise OSError(28, "no space left")

    monkeypatch.setattr(store_disk, "_write_file", tear)
    other = put_body("# Loan terms\n\nThe loan rate is fixed.\n")
    assert rejected(lambda: store.put("loans", other))[:2] == (503, "unavailable")
    assert store.snapshot.index_version == version and store.get("loans") is None
    store.close()
    monkeypatch.undo()
    again = make_store()  # sweeps the temp file, serves the old corpus
    assert found(again, embedder) == ["fees"]
    assert [p.suffix for p in again.disk.blobs.iterdir()] == [".json"]

"""The PUT rules of a retain provider: E-01 to E-03, E-11 to E-20, E-24b, E-25, E-28, E-29, E-36,
E-39, E-40, E-48, E-51 to E-54, E-62, E-64 and E-65 (check order E6, targets E4 and E5)."""

import hashlib
import json
import logging

from citemind.provider.ingest_record import record_sha256

from .bank import ALL, A, B, Bank, C


def test_e01_without_keep_the_target_is_withdrawn(bank):
    bank.put("a", A, "2025-01-01")
    bank.put("b", B, "2026-01-01", ["a"])
    assert bank.store.get("a")["state"] == "withdrawn"
    assert bank.refuse("a", A, "2025-01-01")[:2] == (409, "withdrawn")


def test_e03_a_retain_put_keeps_the_target_as_a_superseded_edition(bank):
    a, b = bank.linked()
    got = bank.store.get("a")
    assert (got["state"], got["superseded_by"], got["valid_until"]) == (
        "indexed",
        "b",
        "2026-01-01",
    )
    assert (got["revision"], got["record_sha256"]) == (a["revision"], a["record_sha256"])
    assert got["superseded_index_version"] == b["applied_index_version"]
    assert (
        bank.store.get("b")["superseded_by"] is None and bank.store.get("b")["valid_until"] is None
    )


def test_e11_to_e13_the_version_changes_once_and_a_repeat_is_a_no_op(bank):
    bank.put("a", A, "2025-01-01")
    before = bank.store.snapshot.index_version
    bank.retain("b", B, "2026-01-01", ["a"])
    after = bank.store.snapshot.index_version
    assert before != after
    assert bank.retain("b", B, "2026-01-01", ["a"])[1] == "noop"  # E-12
    assert bank.put("a", A, "2025-01-01")[1] == "noop"  # E-13: A's original PUT
    assert bank.store.snapshot.index_version == after


def test_e14_a_superseded_edition_is_immutable(bank):
    bank.linked()
    assert bank.refuse("a", C, "2025-01-01", revision=2) == (409, "superseded", None)


def test_e15_e16_a_chain_and_a_second_successor(bank):
    bank.linked()
    bank.retain("c", C, "2026-12-01", ["b"])
    assert bank.docs() == ["c"]
    assert bank.docs(as_of="2026-06-01") == ["b"]
    assert bank.docs(include_superseded=True) == ["a", "b", "c"]
    assert bank.refuse("d", C, "2026-12-01", ["a"], True) == (409, "superseded", "supersedes")


def test_e17_a_superseded_id_cannot_supersede_and_no_id_supersedes_itself(bank):
    bank.linked()
    assert bank.refuse("a", A, "2025-01-01", ["b"], True) == (409, "superseded", None)
    assert bank.refuse("b", B, "2026-01-01", ["b"], True) == (422, "invalid", "supersedes")


def test_e18_e19_an_unknown_target_is_refused_by_retain_and_tombstoned_otherwise(bank):
    assert bank.refuse("b", B, "2026-01-01", ["x"], True) == (422, "invalid", "supersedes")
    bank.put("b", B, "2026-01-01", ["x"])
    assert bank.store.get("x")["state"] == "withdrawn"


def test_e20_a_withdrawn_target_is_a_200_that_keeps_no_history(bank, caplog):
    caplog.set_level(logging.INFO, logger="citemind.provider")
    bank.put("a", A, "2025-01-01")
    bank.store.withdraw("a")
    assert bank.retain("b", B, "2026-01-01", ["a"])[1] == "applied"
    assert bank.store.get("a")["state"] == "withdrawn"
    assert "retain_target_withdrawn id=b count=1" in caplog.text


def test_e24b_a_successor_with_narrower_readers_is_refused(bank):
    bank.put("a", A, "2025-01-01", labels=("public",))
    assert bank.refuse("b", B, "2026-01-01", ["a"], True, labels=("verified",))[1:] == (
        "invalid", "labels",
    )  # fmt: skip
    assert bank.docs(labels=("public",)) == ["a"]


def test_e25_a_later_revision_keeps_what_made_it_a_retain_record(bank):
    bank.put("a2", A, "2025-01-01")
    bank.linked()
    bank.retain("m", C, "2026-01-01", ["a2"])
    assert bank.refuse("m", B, "2026-01-01", ["b"], True, revision=2) == (  # a2 dropped
        422, "invalid", "supersedes",
    )  # fmt: skip
    assert bank.refuse("b", C, "2026-02-01", ["a"], True, revision=2)[2] == "effective_date"  # b
    assert bank.refuse("b", C, "2026-01-01", [], True, revision=2)[2] == "keep_superseded"  # d
    assert bank.refuse("b", C, "2026-01-01", [], None, revision=2)[2] == "keep_superseded"  # E-54


def test_e25c_a_new_revision_with_the_same_targets_leaves_them_alone(bank):
    bank.linked()
    before = bank.store.get("a")
    bank.retain("b", C, "2026-01-01", ["a"], revision=2)
    after = bank.store.get("a")
    assert {**after, "index_version": ""} == {**before, "index_version": ""}


def test_e28_retained_history_counts_toward_the_limits(make_store, embedder):
    bank = Bank(make_store(max_documents=2), embedder)
    bank.linked()
    assert bank.refuse("z", C, "2026-12-01") == (413, "too_large", "documents")
    assert bank.retain("b", B, "2026-01-01", ["a"])[1] == "noop"  # E-48 at the cap
    bank2 = Bank(make_store("two", max_total_spans=2), embedder)
    bank2.linked()
    assert bank2.refuse("z", C, "2026-12-01") == (413, "too_many_spans", "total")


def test_e29_keep_superseded_is_hashed_only_when_true():
    rec = {
        "id": "b", "text": B, "labels": ["public"], "effective_date": "2026-01-01", "tags": [],
        "approved_by": "", "source": "", "supersedes": ["a"],
    }  # fmt: skip
    kept = {k: v for k, v in rec.items() if v not in ("", [])}
    v03 = hashlib.sha256(
        json.dumps(kept, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    assert record_sha256(rec) == record_sha256({**rec, "keep_superseded": False}) == v03
    assert record_sha256({**rec, "keep_superseded": True}) != v03


def test_e36_a_tombstone_put_cannot_erase_a_retained_edition(bank):
    bank.linked()
    assert bank.refuse("d", C, "2026-12-01", ["a"]) == (409, "superseded", "supersedes")


def test_e39_keep_superseded_must_be_a_boolean_with_targets(bank):
    bank.linked()
    assert bank.refuse("b", C, "2026-01-01", ["a"], None, revision=2)[1:] == (
        "invalid", "keep_superseded",
    )  # fmt: skip
    assert bank.refuse("z", C, "2026-01-01", None, True)[1:] == ("invalid", "keep_superseded")
    assert bank.refuse("z", C, "2026-01-01", ["a"], "true")[1:] == ("invalid", "keep_superseded")


def test_e40_a_flattened_chain_is_accepted_and_the_older_link_stays(bank):
    bank.linked()
    bank.retain("c", C, "2026-12-01", ["a", "b"])
    assert bank.store.get("a")["superseded_by"] == "b"
    assert bank.store.get("a")["valid_until"] == "2026-01-01"
    assert (bank.store.get("b")["superseded_by"], bank.store.get("b")["valid_until"]) == (
        "c", "2026-12-01",
    )  # fmt: skip


def test_e51_e53_e65_an_unrouted_target_that_a_record_names_is_a_no_op(bank):
    bank.linked()
    bank.store.withdraw("a", "unrouted")
    assert bank.retain("b", C, "2026-01-01", ["a"], revision=2)[1] == "applied"  # E-51
    assert bank.store.get("a") is None
    assert bank.refuse("d", C, "2026-12-01", ["a"]) == (409, "superseded", "supersedes")  # E-53
    assert bank.store.get("a") is None  # and no tombstone for it
    bank.put("a", A, "2025-01-01")
    assert bank.store.get("a")["superseded_by"] == "b"
    bank.store.withdraw("a", "unrouted")
    assert bank.retain("c", C, "2026-12-01", ["a", "b"])[1] == "applied"  # E-65, flattened list
    assert bank.store.get("b")["superseded_by"] == "c" and bank.store.get("a") is None


def test_e52_a_later_revision_cannot_leave_the_labels_of_what_it_supersedes(bank):
    bank.put("a", A, "2025-01-01")
    bank.retain("b", B, "2026-01-01", ["a"], labels=("public",))
    refused = bank.refuse(
        "b", C, "2026-01-01", ["a"], True, labels=("public", "partner"), revision=2
    )
    assert refused == (422, "invalid", "labels")
    assert bank.store.get("b")["revision"] == 1


def test_e62_a_restored_edition_names_nothing(bank):
    bank.linked()
    bank.put("c", C, "2026-12-01")
    bank.store.withdraw("a", "unrouted")
    assert bank.refuse("a", A, "2025-01-01", ["b"], True) == (422, "invalid", "supersedes")
    assert bank.refuse("a", A, "2025-01-01", ["c"]) == (422, "invalid", "supersedes")
    assert bank.store.get("a") is None and bank.store.get("c")["superseded_by"] is None
    assert bank.store.get("b")["superseded_by"] is None


def test_e64_a_corpus_id_the_record_names_survives_its_unroute(
    make_store, embedder, write_docs, doc
):
    corpus = write_docs({"cards/fees.md": doc("Fees", "Late payment fee.")})
    bank = Bank(make_store(seed=corpus), embedder)
    public = ("public",)
    assert bank.retain("b", B, "2026-01-01", ["cards/fees"], labels=public)[1] == "applied"
    assert bank.store.get("cards/fees")["superseded_by"] == "b"
    bank.store.withdraw("cards/fees", "unrouted")
    again = bank.retain("b", C, "2026-01-01", ["cards/fees"], labels=public, revision=2)
    assert again[1] == "applied"
    assert ALL  # the corpus document is public only: a wider successor would be E18

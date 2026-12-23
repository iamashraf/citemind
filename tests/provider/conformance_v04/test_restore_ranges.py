"""E-71 (rev 7): a restore recomputes the links of every held edition its naming record names."""

from itertools import permutations

import pytest

from .bank import A, B, Bank, C

D = "# Card fees\n\nThe late payment fee is £21.\n"
DATES = {"a": "2025-01-01", "b": "2026-01-01", "d": "2026-06-01"}
TEXT = {"a": A, "b": B, "d": D}
LINKS = {"a": ("b", "2026-01-01"), "b": ("d", "2026-06-01"), "d": ("c", "2026-12-01")}


def unrouted_lineage(bank, ids):
    """E-40: C names the editions in ids and every one of them is then unrouted."""
    for each in ids:
        bank.put(each, TEXT[each], DATES[each])
    bank.retain("c", C, "2026-12-01", list(ids))
    for each in ids:
        bank.store.withdraw(each, "unrouted")


def links(bank, ids):
    return {i: (bank.store.get(i)["superseded_by"], bank.store.get(i)["valid_until"]) for i in ids}


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_e71_a_flattened_chain_ends_the_same_in_either_restore_order(bank, order):
    unrouted_lineage(bank, "ab")
    for each in order:
        bank.put(each, TEXT[each], DATES[each])
    assert links(bank, "ab") == {"a": ("b", "2026-01-01"), "b": ("c", "2026-12-01")}
    assert bank.docs(as_of="2025-06-01") == ["a"]
    assert bank.docs(as_of="2026-06-01") == ["b"]  # never a and b together
    assert bank.docs() == bank.docs(as_of="2027-01-01") == ["c"]


@pytest.mark.parametrize("order", ["".join(p) for p in permutations("abd")])
def test_e71_three_editions_end_the_same_in_every_restore_order(make_store, embedder, order):
    bank = Bank(make_store(order), embedder)
    unrouted_lineage(bank, "abd")
    for each in order:
        bank.put(each, TEXT[each], DATES[each])
    assert links(bank, "abd") == LINKS
    assert [bank.docs(as_of=DATES[i]) for i in "abd"] == [["a"], ["b"], ["d"]]


def test_e71_a_restore_changes_only_the_links_of_the_others(bank):
    unrouted_lineage(bank, "ab")
    bank.put("a", A, "2025-01-01")
    before = bank.store.get("a")
    bank.put("b", B, "2026-01-01")
    after = bank.store.get("a")
    assert (before["superseded_by"], after["superseded_by"]) == ("c", "b")
    assert (after["revision"], after["record_sha256"]) == (
        before["revision"],
        before["record_sha256"],
    )
    assert after["index_version"] == bank.store.get("b")["index_version"] != before["index_version"]


def test_e71_a_restart_keeps_the_recomputed_links(make_store, embedder):
    bank = Bank(make_store(), embedder)
    unrouted_lineage(bank, "ab")
    for each in "ba":
        bank.put(each, TEXT[each], DATES[each])
    bank.store.close()
    again = Bank(make_store(), embedder)
    assert links(again, "ab") == {"a": ("b", "2026-01-01"), "b": ("c", "2026-12-01")}
    assert again.docs(as_of="2026-06-01") == ["b"]

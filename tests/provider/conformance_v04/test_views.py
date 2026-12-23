"""What a request sees: E-04 to E-10, E-21, E-22, E-24a, E-26, E-27, E-34, E-35, E-38, E-46."""

from datetime import UTC, date, datetime, timedelta

import pytest

from citemind.provider.snapshot import build_snapshot
from citemind.provider.spans import evidence_sha256

from .bank import A, B, Bank, C, evidence

VIEWS = [
    ({}, ["b"]),  # E-04
    ({"include_superseded": True}, ["a", "b"]),  # E-05
    ({"as_of": "2025-01-01"}, ["a"]),  # E-06
    ({"as_of": "2025-12-31"}, ["a"]),  # E-07
    ({"as_of": "2026-01-01"}, ["b"]),  # E-08, the end is exclusive
    ({"as_of": "2024-12-31"}, []),  # E-09
    ({"as_of": "2025-06-01", "include_superseded": True}, ["a"]),  # E-10
]


@pytest.mark.parametrize(("view", "want"), VIEWS)
def test_e04_to_e10_each_view_returns_its_editions(bank, view, want):
    bank.linked()
    assert bank.docs(**view) == want


def test_e05_old_editions_say_who_replaced_them_and_when(bank):
    bank.linked()
    seen = {
        e["document_id"]: (e["superseded_by"], e["valid_until"])
        for e in bank.ask(include_superseded=True)
    }
    assert seen == {"a": ("b", "2026-01-01"), "b": (None, None)}


def test_the_filter_runs_before_ranking(bank):
    bank.put("a", A, "2025-01-01")
    bank.retain("b", "# Card fees\n\nA different charge for paying late.\n", "2026-01-01", ["a"])
    exact = evidence(bank.store.snapshot, bank.embedder, "The late payment fee is £12.", k=1)
    assert [e["document_id"] for e in exact] == ["b"]  # the closer old edition took no slot


def test_e15_e21_e22_history_survives_the_successor_and_ends_with_a_delete(bank):
    bank.linked()
    bank.store.withdraw("b")  # E-22
    assert bank.docs() == []
    assert bank.docs(as_of="2025-06-01") == ["a"] and bank.docs(as_of="2026-06-01") == []
    kept = bank.store.get("a")
    assert (kept["superseded_by"], kept["valid_until"]) == ("b", "2026-01-01")
    bank.store.withdraw("a")  # E-21
    assert bank.docs(include_superseded=True) == []
    assert bank.docs(as_of="2025-06-01") == []
    assert bank.refuse("a", A, "2025-01-01")[:2] == (409, "withdrawn")


def test_e24a_an_old_edition_is_gated_by_its_own_labels(bank):
    bank.put("a", A, "2025-01-01")
    bank.retain("b", B, "2026-01-01", ["a"], labels=("public",))
    assert bank.docs(labels=("public",), include_superseded=True) == ["b"]
    assert bank.docs(labels=("public", "verified"), include_superseded=True) == ["a", "b"]


def test_e26_a_same_day_successor_leaves_an_empty_range(bank):
    today = datetime.now(UTC).date().isoformat()
    bank.linked(a_date=today, b_date=today)
    assert bank.store.get("a")["valid_until"] == today
    assert bank.docs(as_of=today) == ["b"]
    assert bank.docs(include_superseded=True) == ["a", "b"]


def test_e27_a_successor_dated_tomorrow_is_the_default_and_a_is_in_force_today(bank):
    today = datetime.now(UTC).date()
    bank.linked(
        a_date=(today - timedelta(days=30)).isoformat(),
        b_date=(today + timedelta(days=1)).isoformat(),
    )
    assert bank.docs() == ["b"]
    assert bank.docs(as_of=today.isoformat()) == ["a"]
    assert date.fromisoformat(bank.store.get("a")["valid_until"]) > today


def test_e34_a_section_two_editions_share_does_not_bring_back_a_deleted_one(bank):
    late = "## Late\n\nThe late payment fee is £{}.\n\n"
    tail = "## Annual\n\nThe annual fee is nothing.\n"
    bank.put("a", "# Card fees\n\n" + late.format(12) + tail, "2025-01-01")
    bank.retain("b", "# Card fees\n\n" + late.format(15) + tail, "2026-01-01", ["a"])
    only_a = evidence_sha256("## Late\n\nThe late payment fee is £12.")
    assert only_a in {e["sha256"] for e in bank.ask(include_superseded=True)}  # the probe is real
    bank.store.withdraw("a")
    for view in ({"as_of": "2025-06-01"}, {"include_superseded": True}):
        got = bank.ask(**view)
        assert "a" not in {e["document_id"] for e in got}
        assert only_a not in {e["sha256"] for e in got}


def test_e35_the_listing_shows_a_retained_edition_as_indexed(bank):
    bank.linked()
    shown = {d["id"]: d for d in bank.store.list(since=datetime(2000, 1, 1, tzinfo=UTC))[0]}
    assert (shown["a"]["state"], shown["a"]["superseded_by"]) == ("indexed", "b")


def test_e38_a_seeded_old_edition_is_a_tombstone_and_a_folder_one_has_no_end(
    make_store, embedder, write_docs, doc
):
    old = doc("Fees", "The late payment fee is 12.", extra="superseded_by: new\n")
    corpus = write_docs({"old.md": old, "new.md": doc("Fees", "The late payment fee is 15.")})
    seeded = Bank(make_store(seed=corpus), embedder)
    for view in ({"as_of": "2026-06-01"}, {"include_superseded": True}, {}):
        assert seeded.docs(**view) == ["new"]
    folder = build_snapshot(corpus, embedder)  # a reader of the folder, not the store
    got = evidence(folder, embedder, include_superseded=True)
    assert {e["document_id"]: e["valid_until"] for e in got} == {"old": None, "new": None}
    assert {e["document_id"] for e in evidence(folder, embedder, as_of="2026-06-01")} == {"new"}


def test_e46_a_merge_returns_the_successor_once(bank):
    a2 = "# Loan fees\n\nThe late payment fee is £9.\n"
    bank.put("a1", A, "2025-01-01")
    bank.put("a2", a2, "2025-01-01")
    bank.retain("b", C, "2026-01-01", ["a1", "a2"])
    assert bank.docs(as_of="2025-06-01") == ["a1", "a2"]
    assert bank.docs(as_of="2026-06-01") == ["b"]

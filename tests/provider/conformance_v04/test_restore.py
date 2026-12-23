"""Restart, kills and E17: E-23, E-45, E-49, E-50, E-63, E-66 and a kill at every step."""

import subprocess
import sys

import pytest

from .bank import A, B, Bank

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

root, step, text = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
store = DocumentStore(root, Bag())
store.start()
store.checkpoint = lambda name: os._exit(9) if name == step else None
store.put("b", {"text": text, "labels": ["public", "verified"], "effective_date": "2026-01-01",
               "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
               "supersedes": ["a"], "keep_superseded": True})
os._exit(0)
"""


def test_e45_a_restart_keeps_the_links_the_dates_and_the_version(make_store, embedder):
    bank = Bank(make_store(), embedder)
    bank.linked()
    before = {i: bank.store.get(i) for i in ("a", "b")}
    bank.store.close()
    again = Bank(make_store(), embedder)
    assert {i: again.store.get(i) for i in ("a", "b")} == before
    assert again.docs() == ["b"] and again.docs(include_superseded=True) == ["a", "b"]
    assert again.docs(as_of="2025-06-01") == ["a"]


def test_e23_an_unrouted_edition_comes_back_as_a_retained_one(bank):
    bank.linked()
    assert bank.store.withdraw("a", "unrouted")[0]["state"] == "unrouted"
    assert bank.put("a", A, "2025-01-01")[1] == "applied"
    got = bank.store.get("a")
    assert (got["superseded_by"], got["valid_until"]) == ("b", "2026-01-01")
    assert bank.docs() == ["b"]


def test_e49_it_also_comes_back_when_its_successor_was_withdrawn_meanwhile(bank):
    bank.linked()
    bank.store.withdraw("b")
    bank.store.withdraw("a", "unrouted")
    bank.put("a", A, "2025-01-01")
    got = bank.store.get("a")
    assert (got["superseded_by"], got["valid_until"]) == ("b", "2026-01-01")
    assert bank.docs() == [] and bank.docs(as_of="2025-06-01") == ["a"]


def test_e50_a_restored_edition_may_not_be_narrower_than_the_record_that_names_it(bank):
    bank.put("a", A, "2025-01-01")
    bank.retain("b", B, "2026-01-01", ["a"], labels=("public",))
    bank.store.withdraw("a", "unrouted")
    assert bank.refuse("a", A, "2025-01-01", labels=("verified",)) == (422, "invalid", "labels")


def test_e63_the_immediate_successor_names_a_restored_edition(bank):
    bank.linked()
    bank.retain("c", B, "2026-12-01", ["a", "b"])
    bank.store.withdraw("a", "unrouted")
    bank.put("a", A, "2025-01-01")
    got = bank.store.get("a")
    assert (got["superseded_by"], got["valid_until"]) == ("b", "2026-01-01")


def test_e66_an_unrouted_successor_leaves_a_dangling_link_that_still_hides_the_edition(bank):
    bank.linked()
    bank.store.withdraw("b", "unrouted")
    assert bank.store.get("a")["superseded_by"] == "b" and bank.docs() == []
    assert bank.docs(as_of="2025-06-01") == ["a"]
    bank.store.withdraw("a", "unrouted")
    bank.put("a", A, "2025-01-01")  # nothing names it any more: v0.3, current
    assert bank.store.get("a")["superseded_by"] is None and bank.docs() == ["a"]


@pytest.mark.parametrize(
    ("step", "committed"), [("blob", False), ("manifest", False), ("commit", True), ("swap", True)]
)
def test_a_kill_during_a_retain_put_is_all_or_nothing(
    make_store, embedder, tmp_path, step, committed
):
    store = make_store()
    Bank(store, embedder).put("a", A, "2025-01-01")
    store.close()
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", CHILD, str(store.disk.root), step, B],
        capture_output=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 9, done.stderr.decode()[-500:]
    bank = Bank(make_store(), embedder)
    if committed:
        assert bank.store.get("a")["superseded_by"] == "b"
        assert bank.docs() == ["b"] and bank.docs(include_superseded=True) == ["a", "b"]
    else:
        assert bank.store.get("b") is None and bank.store.get("a")["superseded_by"] is None
        assert bank.docs() == ["a"]

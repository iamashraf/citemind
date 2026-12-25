"""The PUT document id is the contract's pattern, and no id can leave the corpus or collide."""

import re

import pytest

from citemind.provider.ingest_record import DOC_ID_PATTERN, RESERVED, valid_id
from citemind.provider.server.ground import ID_PATTERN
from citemind.provider.spans import Span, evidence_id

CONTRACT_PATTERN = "^[a-z0-9][a-z0-9-]{0,99}$"  # citelab CONTRACT_ID_PATTERN (openapi DocumentPut)


def span(doc_id: str) -> Span:
    return Span(doc_id, 1, "T", (), "x", frozenset({"public"}), "2026-01-01", None)


def test_the_published_pattern_is_the_contract_pattern():
    assert DOC_ID_PATTERN == CONTRACT_PATTERN


@pytest.mark.parametrize("doc_id", ["a", "2026-fees", "0", "a-b-c", "a" * 100, "9" + "-" * 99])
def test_contract_ids_are_accepted(doc_id):
    assert valid_id(doc_id)


@pytest.mark.parametrize(
    "doc_id",
    ["", "a" * 101, "A", "-a", "a/b", "../a", "..", ".", "a.b", "a\\b", "a%2fb", "a b", "a\n",
     "é", "a\x00", "a:b", "a@b", "a#b", *RESERVED],
)  # fmt: skip
def test_no_id_can_leave_the_corpus_or_hide_in_one(doc_id):
    assert not valid_id(doc_id)
    assert not re.fullmatch(DOC_ID_PATTERN, doc_id) or doc_id in RESERVED


def test_distinct_ids_give_distinct_evidence_ids_that_match_the_wire_pattern():
    ids = ["a", "a-", "a--", "2026-fees", "fees-2026", "a" * 100, "a" * 99 + "b", "0" * 100]
    out = [evidence_id(span(i), "citemind") for i in ids]
    assert len(set(out)) == len(ids)
    assert all(ID_PATTERN.match(o) for o in out)
    assert all(
        o.startswith("citemind:" + i) for o, i in zip(out, ids, strict=True)
    )  # not rewritten

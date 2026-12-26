import ast
import hashlib
import os
import re
from pathlib import Path

import pytest

from citemind.provider.adapter_synapse import parse_document
from citemind.provider.spans import Span, evidence_id, evidence_sha256, normalise, split_spans

SEED = Path(
    os.environ.get(
        "CITEMIND_SYNAPSE_SEED",
        Path(__file__).parents[3] / "synapse/seed/sample-bank/knowledge/docs",
    )
)
CITETRAIL = Path(
    os.environ.get(
        "CITEMIND_CITETRAIL_GROUND",
        Path(__file__).parents[3] / "ask-okf/src/citetrail/ground.py",
    )
)
ID_PATTERN = re.compile(r"[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9._:@#/-]{1,200}")
FENCE = "```"
RAW = (
    "---\naudience: public\neffective_date: 2026-01-01\n---\n"
    "# Doc\n\nIntro.\n\n## One\n\nA.\n\n### Deep\n\nB.\n\n## Two\n\n"
    f"{FENCE}\n# not a heading\n{FENCE}\n"
)


def spans_of(raw=RAW, doc_id="d"):
    return split_spans(parse_document(doc_id, raw))


def test_split_by_heading_with_paths():
    s = spans_of()
    assert [x.heading_path for x in s] == [
        ("Doc",),
        ("Doc", "One"),
        ("Doc", "One", "Deep"),
        ("Doc", "Two"),
    ]
    assert [x.n for x in s] == [0, 1, 2, 3]
    assert s[3].text.endswith(f"# not a heading\n{FENCE}")


def test_embed_text_has_title_and_heading_but_text_does_not():
    s = spans_of()[1]
    assert s.embed_text == f"Doc > One\n{s.text}"
    assert "Doc >" not in s.text


@pytest.mark.skipif(
    not SEED.is_dir(), reason=f"cross-repo check: synapse seed corpus not found at {SEED}"
)
def test_span_text_is_verbatim_substring_of_every_seed_file():
    count = 0
    for p in SEED.glob("*.md"):
        raw = p.read_bytes().decode()
        rec = parse_document(p.stem, raw)
        if rec is None:
            continue
        for s in split_spans(rec):
            assert s.text in raw
            count += 1
    assert count > 100


def test_heading_only_section_is_dropped():
    raw = "---\naudience: public\n---\n# T\n\n## Empty\n\n## Full\n\nx\n"
    assert [x.heading_path for x in spans_of(raw)] == [("T", "Full")]


def test_ids_unique_for_same_stem_in_different_folders():
    a = spans_of(doc_id="cards/fees")[0]
    b = spans_of(doc_id="loans/fees")[0]
    ids = {evidence_id(a, "citemind"), evidence_id(b, "citemind")}
    assert len(ids) == 2
    assert all(ID_PATTERN.fullmatch(i) for i in ids)
    assert evidence_id(a, "citemind") == "citemind:cards/fees@2026-01-01#s0"


def test_odd_path_chars_are_cleaned_and_stay_distinct():
    a = Span("a b", 0, "t", (), "x", frozenset(), "", None)
    b = Span("a_b", 0, "t", (), "x", frozenset(), "", None)
    ia, ib = evidence_id(a, "citemind"), evidence_id(b, "citemind")
    assert ia != ib
    assert ID_PATTERN.fullmatch(ia)


@pytest.mark.skipif(
    not CITETRAIL.is_file(), reason=f"cross-repo check: citetrail source not found at {CITETRAIL}"
)
def test_evidence_sha256_matches_citetrail():
    tree = ast.parse(CITETRAIL.read_text())
    node = next(n for n in tree.body if getattr(n, "name", "") == "normalise")
    ns: dict = {}
    exec("import unicodedata\n" + ast.unparse(node), ns)  # noqa: S102 - sibling repo source
    for text in ["a  b\n c", "ﬁne\xa0print\t\n", "\n# H\n\n| a | b |\n"]:
        assert normalise(text) == ns["normalise"](text)
        assert evidence_sha256(text) == hashlib.sha256(ns["normalise"](text).encode()).hexdigest()

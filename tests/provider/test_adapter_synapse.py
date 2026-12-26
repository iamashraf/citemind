import os
from pathlib import Path

import pytest

from citemind.provider.adapter_synapse import parse_document

SEED = Path(
    os.environ.get(
        "CITEMIND_SYNAPSE_SEED",
        Path(__file__).parents[3] / "synapse/seed/sample-bank/knowledge/docs",
    )
)
needs_seed = pytest.mark.skipif(
    not SEED.is_dir(), reason=f"cross-repo check: synapse seed corpus not found at {SEED}"
)


def test_audience_and_extra_labels_and_scope():
    raw = (
        "---\naudience: verified\nlabels: [team-a]\nscope: bot1\n"
        "effective_date: 2026-01-01\ntags: a, b\n---\n# T\n\nx\n"
    )
    r = parse_document("d", raw)
    assert r.labels == {"verified", "team-a", "agent:bot1"}
    assert r.tags == ("a", "b")
    assert r.effective_date == "2026-01-01"
    assert r.text == "# T\n\nx\n"


def test_no_audience_gives_no_labels():
    assert parse_document("d", "---\ntags: x\n---\n# T\n\nx\n").labels == frozenset()


def test_no_front_matter_is_skipped():
    assert parse_document("README", "plain text\n") is None


@needs_seed
def test_seed_superseded_and_verified():
    old = parse_document("fees-cards-2025", (SEED / "fees-cards-2025.md").read_text())
    assert old.superseded_by == "fees-cards"
    assert old.labels == {"public"}
    docs = (p for p in SEED.glob("*.md") if p.stem != "README")
    labels = [parse_document(p.stem, p.read_text()).labels for p in docs]
    assert frozenset({"verified"}) in labels

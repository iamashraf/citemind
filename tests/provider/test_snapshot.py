import dataclasses
import logging
import os
from pathlib import Path

import numpy as np
import pytest

from citemind.provider.snapshot import _version, build_snapshot

SEED = Path(
    os.environ.get(
        "CITEMIND_SYNAPSE_SEED",
        Path(__file__).parents[3] / "synapse/seed/sample-bank/knowledge/docs",
    )
)
PUBLIC = frozenset({"public"})


def top_ids(snap, query, labels, embedder, k=10):
    q = embedder.embed([query])[0]
    return [s.doc_id for s, _ in snap.search(q, frozenset(labels), k)]


def test_labels_filter_before_ranking(write_docs, doc, embedder):
    folder = write_docs(
        {
            "pub.md": doc(body="alpha beta"),
            "ver.md": doc(body="alpha beta alpha beta alpha beta", audience="verified"),
        }
    )
    snap = build_snapshot(folder, embedder)
    q = embedder.embed(["alpha beta"])[0]
    # the verified span is the better match, but k=1 under public must still return pub
    assert [s.doc_id for s, _ in snap.search(q, PUBLIC, 1)] == ["pub"]
    assert {s.doc_id for s, _ in snap.search(q, PUBLIC | {"verified"}, 5)} == {"pub", "ver"}


def test_span_needs_all_its_labels(write_docs, doc, embedder):
    snap = build_snapshot(write_docs({"a.md": doc(extra="labels: [team-a]\n")}), embedder)
    assert top_ids(snap, "fees", PUBLIC, embedder) == []
    assert top_ids(snap, "fees", PUBLIC | {"team-a"}, embedder) == ["a"]


def test_span_without_labels_is_invisible(write_docs, doc, embedder):
    raw = "---\ntags: x\neffective_date: 2026-01-01\n---\n# T\n\nbody\n"
    snap = build_snapshot(write_docs({"a.md": raw}), embedder)
    assert len(snap.spans) == 1
    assert top_ids(snap, "body", {"public", "verified", "agent:x"}, embedder) == []


def test_superseded_dropped_before_ranking(write_docs, doc, embedder):
    folder = write_docs(
        {
            "old.md": doc(body="alpha beta alpha beta", extra="superseded_by: new\n"),
            "new.md": doc(body="alpha"),
        }
    )
    snap = build_snapshot(folder, embedder)
    q = embedder.embed(["alpha beta"])[0]
    assert [s.doc_id for s, _ in snap.search(q, PUBLIC, 1)] == ["new"]


def test_index_version_stable_and_sensitive(write_docs, doc, embedder, tmp_path):
    base = {"a.md": doc(body="one"), "b.md": doc(body="two")}
    v = build_snapshot(write_docs(base), embedder).index_version
    assert build_snapshot(tmp_path, embedder).index_version == v
    for change in [
        {"a.md": doc(body="one!")},  # text
        {"a.md": doc(body="one", extra="labels: [x]\n")},  # extra label
        {"a.md": doc(body="one", audience="verified")},  # audience label
        {"a.md": doc(body="one", date="2026-02-01")},  # date
        {"a.md": doc(body="one", extra="superseded_by: b\n")},  # superseded
    ]:
        assert build_snapshot(write_docs(change), embedder).index_version != v
        write_docs(base)
    assert build_snapshot(tmp_path, embedder).index_version == v


@pytest.mark.parametrize("field,value", [("title", "Other"), ("heading_path", ("Fees", "Late"))])
def test_a_title_or_heading_change_alone_changes_the_index_version(
    write_docs, doc, embedder, field, value
):
    spans = build_snapshot(write_docs({"a.md": doc(body="one")}), embedder).spans
    edited = [dataclasses.replace(spans[0], **{field: value}), *spans[1:]]
    assert _version(edited, "m") != _version(spans, "m")  # evidence shows both; the host caches


def test_snapshot_is_immutable(write_docs, doc, embedder):
    snap = build_snapshot(write_docs({"a.md": doc()}), embedder)
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.index_version = "x"
    with pytest.raises(ValueError):
        snap.vectors[0, 0] = 9.0
    with pytest.raises(AttributeError):
        snap.spans.append(None)


def test_rows_are_unit_and_empty_folder_is_safe(write_docs, doc, embedder, tmp_path):
    snap = build_snapshot(write_docs({"a.md": doc()}), embedder)
    assert np.allclose(np.linalg.norm(snap.vectors, axis=1), 1.0)
    empty = build_snapshot(tmp_path / "nothing", embedder)
    assert empty.search([1.0] * 64, PUBLIC, 5) == []


@pytest.mark.skipif(
    not SEED.is_dir(), reason=f"cross-repo check: synapse seed corpus not found at {SEED}"
)
def test_seed_corpus_current_edition_outranks_superseded(embedder):
    snap = build_snapshot(SEED, embedder)
    ids = {s.doc_id for s in snap.spans}
    assert "fees-cards-2025" in ids
    assert "README" not in ids
    hits = top_ids(snap, "card fees debit abroad", PUBLIC | {"verified"}, embedder, k=50)
    assert "fees-cards-2025" not in hits
    assert "fees-cards" in hits


def test_documents_with_no_valid_date_are_never_indexed(write_docs, doc, embedder, caplog):
    caplog.set_level(logging.WARNING, logger="citemind.provider")
    folder = write_docs(
        {
            "ok.md": doc(body="alpha"),
            "nodate.md": "---\naudience: public\n---\n# T\n\nSECRET-BODY\n",
            "impossible.md": doc(body="SECRET-BODY", date="2026-02-30"),
            "quoted.md": doc(body="SECRET-BODY", date='"2026-02-30"'),
            "compact.md": doc(body="SECRET-BODY", date="20260101"),
            "bad-yaml.md": "---\naudience: [oops\n---\n# T\n\nSECRET-BODY\n",
        }
    )
    crlf = b"---\r\naudience: public\r\neffective_date: 2026-01-01\r\n---\r\n# T\r\n"
    (folder / "crlf.md").write_bytes(crlf)
    (folder / "bom.md").write_bytes(b"\xef\xbb\xbf" + doc().encode())
    snap = build_snapshot(folder, embedder)
    assert {s.doc_id for s in snap.spans} == {"ok"}
    assert dict(snap.skipped) == {
        "nodate": "bad_effective_date", "impossible": "no_readable_front_matter",
        "quoted": "bad_effective_date",
        "compact": "bad_effective_date", "bad-yaml": "no_readable_front_matter",
        "crlf": "bom_or_crlf", "bom": "bom_or_crlf",
    }  # fmt: skip
    assert "nodate" in caplog.text and "SECRET-BODY" not in caplog.text


def test_symlink_out_of_the_corpus_is_skipped(doc, embedder, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.md").write_text(doc(body="SECRET-BODY"))
    inside = tmp_path / "corpus"
    inside.mkdir()
    (inside / "leak.md").symlink_to(outside / "leak.md")
    snap = build_snapshot(inside, embedder)
    assert snap.spans == () and snap.skipped == (("leak", "outside_corpus"),)

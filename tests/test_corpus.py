import json

from citemind import corpus
from citemind.corpus import chunk_paragraphs, estimate_tokens

DOC = """---
audience: public
tags: a, b
---
# Overdraft

An overdraft   lets you
borrow.

## Limits

You must be 18 or older.
"""


def para(n_words: int, tag: str) -> str:
    return " ".join([tag] * n_words)


def test_paragraphs_drop_front_matter_and_normalize_whitespace():
    assert corpus.paragraphs_of(DOC) == [
        "# Overdraft",
        "An overdraft lets you borrow.",
        "## Limits",
        "You must be 18 or older.",
    ]


def test_chunks_break_on_paragraph_boundaries():
    paras = [para(300, "a"), para(300, "b"), para(300, "c")]
    chunks = chunk_paragraphs(paras, size=500, overlap=0)
    assert chunks == ["\n\n".join(paras[:1]), paras[1], paras[2]]


def test_chunks_repeat_overlap_from_previous_chunk():
    paras = [para(100, "a"), para(100, "b"), para(100, "c")]
    chunks = chunk_paragraphs(paras, size=300, overlap=150)
    assert chunks[0].endswith(paras[1])
    assert chunks[1].startswith(paras[1])


def test_oversized_paragraph_is_never_split():
    big = para(1000, "x")
    assert chunk_paragraphs([big], size=100, overlap=10) == [big]


def test_estimate_tokens_rounds_up():
    assert estimate_tokens("one two three") == 4


def test_build_chunks_names_each_chunk_after_its_document(tmp_path):
    (tmp_path / "b-fees.md").write_text(DOC)
    (tmp_path / "a-cards.md").write_text("Cards are free.")
    (tmp_path / "README.md").write_text("index only")
    chunks = corpus.build_chunks(tmp_path, size=1000, overlap=100)
    assert [(c.chunk_id, c.chapter) for c in chunks] == [
        ("c_0001", "a-cards"),
        ("c_0002", "b-fees"),
    ]
    assert "audience" not in chunks[1].text


def test_version_line_keeps_what_tells_documents_apart(tmp_path):
    raw = (
        "---\neffective_date: 2025-01-01\nsuperseded_by: fees-cards\n---\n# Card fees\n\nFee is 5."
    )
    (tmp_path / "old.md").write_text(raw)
    text = corpus.build_chunks(tmp_path, 1000, 100)[0].text
    assert (
        text.splitlines()[2] == "Effective from 2025-01-01. Superseded by the document fees-cards."
    )
    assert corpus.version_line("# no header") == ""


def test_chunks_round_trip(tmp_path):
    (tmp_path / "doc.md").write_text(DOC)
    chunks = corpus.build_chunks(tmp_path, 1000, 100)
    out = tmp_path / "out" / "chunks.jsonl"
    corpus.write_chunks(chunks, out)
    assert corpus.read_chunks(out) == chunks
    assert json.loads(out.read_text().splitlines()[0])["chunk_id"] == "c_0001"

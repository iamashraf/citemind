import json

from memo import corpus
from memo.corpus import chunk_paragraphs, estimate_tokens

RAW = """Header text
*** START OF THE PROJECT GUTENBERG EBOOK X ***

CONTENTS

    I. FIRST

CHAPTER I.

FIRST TITLE

“Hello,” said _Tom_.

[Illustration: “A caption”]

It’s late.

CHAPTER II.

SECOND TITLE

Another   day
wraps here.

THE END.

*** END OF THE PROJECT GUTENBERG EBOOK X ***
License text here.
"""


def para(n_words: int, tag: str) -> str:
    return " ".join([tag] * n_words)


def test_clean_strips_boilerplate_and_normalizes():
    paras = corpus.clean(RAW)
    joined = "\n".join(paras)
    for junk in ("Header", "CONTENTS", "License", "Illustration", "THE END", "“", "_"):
        assert junk not in joined
    assert paras[0] == "CHAPTER I."
    assert '"Hello," said Tom.' in paras
    assert "Another day wraps here." in paras


def test_split_chapters_labels_with_title():
    chapters = corpus.split_chapters(corpus.clean(RAW))
    assert [label for label, _ in chapters] == [
        "CHAPTER I. FIRST TITLE",
        "CHAPTER II. SECOND TITLE",
    ]
    assert chapters[0][1] == ['"Hello," said Tom.', "It's late."]


def test_chunks_break_on_paragraph_boundaries():
    paras = [para(30, f"p{i}") for i in range(10)]  # 40 tokens each
    chunks = chunk_paragraphs(paras, size=100, overlap=0)
    assert len(chunks) > 1
    for chunk in chunks:
        assert all(p in paras for p in chunk.split("\n\n"))
        assert estimate_tokens(chunk) <= 100
    assert "\n\n".join(chunks) == "\n\n".join(paras)


def test_overlap_repeats_trailing_paragraphs():
    paras = [para(30, f"p{i}") for i in range(10)]
    chunks = chunk_paragraphs(paras, size=130, overlap=50)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.split("\n\n")[-1] == nxt.split("\n\n")[0]
    covered = {p for c in chunks for p in c.split("\n\n")}
    assert covered == set(paras)


def test_oversized_paragraph_is_kept_whole():
    big = para(300, "big")
    chunks = chunk_paragraphs([para(10, "a"), big], size=100, overlap=10)
    assert chunks[-1] == big


def test_build_chunks_ids_positions_and_chapters():
    chunks = corpus.build_chunks(RAW, size=1000, overlap=100)
    assert [c.chunk_id for c in chunks] == ["c_0001", "c_0002"]
    assert [c.position for c in chunks] == [0, 1]
    assert chunks[1].chapter == "CHAPTER II. SECOND TITLE"
    assert all("GUTENBERG" not in c.text for c in chunks)


def test_write_chunks_jsonl(tmp_path):
    out = tmp_path / "corpus" / "chunks.jsonl"
    corpus.write_chunks(corpus.build_chunks(RAW, 1000, 100), out)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert set(rows[0]) == {"chunk_id", "chapter", "position", "text"}


def test_overlap_falls_back_to_trailing_sentences_when_last_paragraph_is_long():
    speech = " ".join(f"Sentence {i} of the long speech." for i in range(20))
    chunks = chunk_paragraphs([para(60, "a"), speech, para(60, "b")], size=260, overlap=40)
    assert len(chunks) == 2
    assert chunks[1].startswith("Sentence ")
    assert chunks[0].endswith(chunks[1].split("\n\n")[0])
    assert estimate_tokens(chunks[1].split("\n\n")[0]) <= 40

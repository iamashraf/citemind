"""Sub-spans: the paragraphs, list items and table rows a section is also embedded by."""

from test_spans import spans_of

from citemind.provider.subspans import sub_texts

TABLE = (
    "| Payment | Everyday | Premier |\n|---|:-:|---:|\n"
    "| Stopping a cheque | £10 | Free |\n| CHAPS, sent | £25 |  |\n"
)


def test_paragraphs_list_items_and_rows_each_become_one_sub_span():
    body = (
        "Intro line one\ncontinues here.\n\nSecond paragraph.\n\n"
        "- first item\n  wraps on\n* second item\n3. numbered\n\n" + TABLE
    )
    assert sub_texts("## Fees\n\n" + body) == (
        "Intro line one continues here.",
        "Second paragraph.",
        "first item wraps on",
        "second item",
        "numbered",
        "Stopping a cheque: Everyday £10; Premier Free",
        "CHAPS, sent: Everyday £25",
    )


def test_a_section_with_one_block_has_no_sub_span():
    assert sub_texts("## Fees\n\nOnly one paragraph.\nStill the same one.") == ()
    assert sub_texts("## Fees\n\n- the only item") == ()


def test_a_fenced_block_is_one_sub_span_and_its_headings_are_not_split():
    fence = "```\n# not a heading\n\nstill code\n```"
    assert sub_texts(f"## Code\n\nBefore.\n\n{fence}\n") == (
        "Before.",
        "# not a heading still code",
    )


def test_the_heading_line_is_not_a_sub_span_and_text_without_one_still_splits():
    assert sub_texts("One.\n\nTwo.") == ("One.", "Two.")
    assert sub_texts("# Title\n\nOne.\n\nTwo.") == ("One.", "Two.")


def test_a_table_without_a_header_separator_or_with_ragged_rows_is_still_deterministic():
    assert sub_texts("## T\n\n| a | b |\n| x | y | z |\n| solo |") == (
        "a: b",
        "x: y; z",
        "solo",
    )
    assert sub_texts("## T\n\n| a | b |\n| x | y | z |\n| solo |") == sub_texts(
        "## T\n\n| a | b |\n| x | y | z |\n| solo |"
    )


def test_sub_embed_text_carries_the_title_and_heading_like_the_section_does():
    head = "---\naudience: public\neffective_date: 2026-01-01\n---\n"
    s = spans_of(f"{head}# Doc\n\n## One\n\nA.\n\nB.\n")
    one = next(x for x in s if x.heading_path[-1] == "One")
    assert one.sub_embed_texts == ("Doc > One\nA.", "Doc > One\nB.")

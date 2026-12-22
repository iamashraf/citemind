import json
from pathlib import Path

import pytest

from citemind.corpus import Chunk
from citemind.generate import consolidate, cross, extract, surface, verify
from citemind.generate.dedupe import dedupe
from citemind.generate.generator import Generator
from citemind.generate.records import QA, QAType, figures, is_clean
from fakes import FnLLM

CHUNKS = [
    Chunk("c_0001", "CH 1", 0, "Hale found a key."),
    Chunk("c_0002", "CH 1", 1, "Hale opened a door."),
    Chunk("c_0003", "CH 2", 2, "Orme lost a ring."),
]


def pairs(*qa):
    return [{"question": q, "answer": a} for q, a in qa]


def qa(id, q, a, chunk="c_0001", type=QAType.DIRECT, pass_no=1):
    return QA(id, q, a, type, [chunk], pass_no)


def test_extract_asks_both_kinds_per_chunk_and_drops_leaks():
    def reply(prompt, opts):
        if "follow from the passage" in prompt:
            return json.dumps({"qa_pairs": pairs(("Who owns the key?", "Hale"))})
        return json.dumps(
            {"qa_pairs": pairs(("What did Hale find?", "A key"), ("In this passage?", "x"))}
        )

    llm = FnLLM(reply)
    out = extract.run(Generator(llm), CHUNKS)
    assert llm.calls == 2 * len(CHUNKS)
    assert [r.type for r in out[:2]] == [QAType.DIRECT, QAType.INDIRECT]
    assert len(out) == 2 * len(CHUNKS) and all(r.pass_no == 1 for r in out)
    assert out[0].id == "p1_000001" and out[0].source_chunks == ["c_0001"]


def test_extract_samples_again_with_a_new_salt():
    seeds = []

    def reply(prompt, opts):
        seeds.append(opts.get("seed"))
        return json.dumps({"qa_pairs": pairs(("What did Hale find?", "A key"))})

    llm = FnLLM(reply)
    out = extract.run(Generator(llm), CHUNKS[:1], samples=2)
    assert llm.calls == 4 and len(out) == 4 and len(set(seeds)) == 2


def test_extract_gives_each_chunk_the_text_before_it():
    seen = []

    def reply(prompt, opts):
        seen.append(prompt)
        return json.dumps({"qa_pairs": []})

    extract.run(Generator(FnLLM(reply)), CHUNKS)
    second = [p for p in seen if "Hale opened a door." in p.split("Passage:")[1]]
    assert second and all("Hale found a key." in p.split("Passage:")[0] for p in second)
    first = [p for p in seen if "Hale found a key." in p.split("Passage:")[1]]
    assert all("(none)" in p.split("Passage:")[0] for p in first)


def test_extract_gives_no_earlier_text_across_documents():
    seen = []

    def reply(prompt, opts):
        seen.append(prompt)
        return json.dumps({"qa_pairs": []})

    extract.run(Generator(FnLLM(reply)), CHUNKS)
    third = [p for p in seen if "Orme lost a ring." in p.split("Passage:")[1]]
    assert third and all("(none)" in p.split("Passage:")[0] for p in third)


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [
        ("2.75% of the amount", "2.99% of the amount", 2),
        ("£3 for each cash withdrawal", "£5 for each cash withdrawal", 2),
        ("£1,000 a day", "£1,000 per day", 1),
    ],
)
def test_dedupe_never_merges_different_figures(first, second, kept):
    q = "What is the cash fee abroad?"
    assert len(dedupe([qa("a", q, first), qa("b", q, second)])) == kept


@pytest.mark.parametrize(
    ("answer", "clean"),
    [
        ("We send a text with a code.", True),
        ("By text message.", True),
        ("As mentioned in the passage.", False),
        ("The text says so.", False),
    ],
)
def test_leak_filter_allows_text_messages(answer, clean):
    assert is_clean("How does Synapse Bank send a code?", answer) is clean


def test_extract_prompt_examples_hold_no_corpus_figure():
    corpus = " ".join(p.read_text() for p in Path("corpus/synapse-docs").rglob("*.md"))
    for name in ("direct", "indirect"):
        prompt = Path(f"prompts/gen_extract_{name}.txt").read_text()
        assert "Orbit Saver" in prompt and not figures(prompt.split("£", 1)[1][:6]) & figures(
            corpus
        )


def test_parse_merged_needs_two_valid_distinct_sources():
    items = [
        {"question": "q", "answer": "a", "from": [2, 1, 1]},
        {"question": "q", "answer": "a", "from": [1]},
        {"question": "q", "answer": "a", "from": [1, 9]},
        {"question": "q", "answer": "a"},
    ]
    assert consolidate.parse_merged({"merged_pairs": items}, 3) == [
        {"question": "q", "answer": "a", "from": [1, 2]}
    ]


def test_consolidate_merges_across_neighbouring_chunks_and_unions_sources():
    given = [
        qa("p1_000001", "Who found the key?", "Hale", "c_0001"),
        qa("p1_000002", "Who opened the door?", "Hale", "c_0002"),
        qa("p1_000003", "Who lost the ring?", "Orme", "c_0003"),
    ]
    merged = {"question": "What did Hale find and open?", "answer": "A key, a door", "from": [1, 2]}

    def reply(prompt, opts):
        return json.dumps({"merged_pairs": [merged] if "found the key" in prompt else []})

    out = consolidate.run(Generator(FnLLM(reply)), CHUNKS, given)
    assert [(r.type, r.source_chunks, r.pass_no) for r in out] == [
        (QAType.MERGED, ["c_0001", "c_0002"], 2)
    ]


def test_consolidate_windows_do_not_overlap():
    chunks = [Chunk(f"c_{i:04d}", "CH 1", i, "t") for i in range(1, 5)]
    given = [
        qa(f"p1_{i}{j}", f"q{i}{j}?", "a", c.chunk_id) for i, c in enumerate(chunks) for j in "ab"
    ]
    llm = FnLLM(lambda p, o: json.dumps({"merged_pairs": []}))
    consolidate.run(Generator(llm), chunks, given)
    assert llm.calls == 2  # (c1, c2) and (c3, c4); a stride of 1 would make 3


def verify_llm(fixes_needed):
    """Check passes once the question no longer says VAGUE; the fix removes it after N tries."""
    state = {"fixes": 0}

    def reply(prompt, opts):
        if "is_self_contained" in prompt:
            return json.dumps({"is_self_contained": "VAGUE" not in prompt})
        state["fixes"] += 1
        vague = state["fixes"] % fixes_needed != 0 if fixes_needed else True
        return json.dumps(
            {"question": f"VAGUE q{state['fixes']}" if vague else "Fixed q", "answer": "a"}
        )

    return FnLLM(reply)


def test_verify_keeps_clean_pairs_fixes_fixable_and_drops_hopeless():
    given = [qa("p1_000001", "Who found the key?", "Hale")]
    llm = verify_llm(2)
    out = verify.run(Generator(llm), CHUNKS, given + [qa("p1_000002", "VAGUE q", "a")])
    assert [r.question for r in out] == ["Who found the key?", "Fixed q"]
    assert all(r.pass_no == 3 for r in out)

    llm = verify_llm(0)  # fix never helps
    out = verify.run(Generator(llm), CHUNKS, [qa("p1_000001", "VAGUE q", "a")])
    assert out == []
    fixes = llm.calls - (verify.MAX_FIX_ATTEMPTS + 1)
    assert fixes == verify.MAX_FIX_ATTEMPTS


def test_verify_stops_when_a_fix_returns_the_pair_unchanged():
    def reply(prompt, opts):
        if "is_self_contained" in prompt:
            return json.dumps({"is_self_contained": False})
        return json.dumps({"question": "q", "answer": "a"})

    llm = FnLLM(reply)
    assert verify.run(Generator(llm), CHUNKS, [qa("p1_000001", "q", "a")]) == []
    assert llm.calls == 2  # one check, one fix, no further tries


def test_verify_rejects_a_fix_that_leaks_the_source():
    def reply(prompt, opts):
        if "is_self_contained" in prompt:
            return json.dumps({"is_self_contained": "VAGUE" not in prompt})
        return json.dumps({"question": "In this passage?", "answer": "a"})

    out = verify.run(Generator(FnLLM(reply)), CHUNKS, [qa("p1_000001", "VAGUE q", "a")])
    assert out == []


def test_verify_fixes_a_pair_that_leaks_the_source():
    def reply(prompt, opts):
        if "is_self_contained" in prompt:
            return json.dumps({"is_self_contained": True})
        return json.dumps({"question": "Fixed", "answer": "a"})

    out = verify.run(Generator(FnLLM(reply)), CHUNKS, [qa("p1_000001", "In this passage?", "a")])
    assert [r.question for r in out] == ["Fixed"]


def test_surface_makes_one_call_per_chunk():
    llm = FnLLM(lambda p, o: json.dumps({"entity_pairs": pairs(("Who found a key?", "Hale"))}))
    given = [
        qa("p1_000001", "q1", "a", "c_0001", pass_no=3),
        qa("p1_000002", "q2", "a", "c_0001", pass_no=3),
        qa("p1_000003", "q3", "a", "c_0003", pass_no=3),
    ]
    out = surface.run(Generator(llm), given)
    assert llm.calls == 2
    assert [(r.type, r.source_chunks, r.pass_no) for r in out] == [
        (QAType.ENTITY, ["c_0001"], 4),
        (QAType.ENTITY, ["c_0003"], 4),
    ]


def test_parse_cross_checks_type_and_sources():
    good = {"type": "converging_clues", "question": "q", "answer": "a"}
    items = [
        {**good, "source_chunks": ["c_0003", "c_0001"]},
        {**good, "source_chunks": ["c_0001"]},
        {**good, "source_chunks": ["c_0002", "c_0003"]},
        {**good, "source_chunks": ["c_0001", "c_0099"]},
        {**good, "type": "other", "source_chunks": ["c_0001", "c_0003"]},
    ]
    out = cross.parse_cross({"cross_pairs": items}, {"c_0001", "c_0002", "c_0003"}, "c_0001")
    assert [o["source_chunks"] for o in out] == [["c_0001", "c_0003"]]


def test_parse_cross_skips_an_item_with_unhashable_sources():
    good = {"type": "converging_clues", "question": "q", "answer": "a"}
    items = [
        {**good, "source_chunks": ["c_0001", ["c_0003"]]},
        {**good, "source_chunks": ["c_0001", "c_0003"]},
    ]
    out = cross.parse_cross({"cross_pairs": items}, {"c_0001", "c_0003"}, "c_0001")
    assert [o["source_chunks"] for o in out] == [["c_0001", "c_0003"]]


def test_cross_pairs_anchor_with_other_chapters_only():
    given = [
        qa("p1_000001", "Who found the key?", "Hale", "c_0001", pass_no=3),
        qa("p1_000002", "Who opened the door?", "Hale", "c_0002", pass_no=3),
        qa("p1_000003", "What did Orme lose besides the ring?", "Hale's key", "c_0003", pass_no=3),
    ]
    seen = []

    def reply(prompt, opts):
        seen.append(prompt)
        anchor = prompt.split("Anchor:")[1].split("Candidates:")[0]
        item = {"type": "parallel_property", "question": "Which?", "answer": "A and B"}
        item["source_chunks"] = ["c_0001", "c_0003"] if "c_0001" in anchor else []
        return json.dumps({"cross_pairs": [item]})

    out = cross.run(Generator(FnLLM(reply)), CHUNKS, given)
    assert [(r.type, r.source_chunks, r.pass_no) for r in out] == [
        (QAType.PARALLEL_PROPERTY, ["c_0001", "c_0003"], 5)
    ]
    first = [p for p in seen if "Who found the key?" in p.split("Candidates:")[0]][0]
    assert "c_0002" not in first.split("Candidates:")[1]  # same chapter as the anchor
    assert "c_0003" in first.split("Candidates:")[1]


def _candidates_offered(monkeypatch, given, chunks, anchor_text, shared=1):
    monkeypatch.setattr(cross, "SHARED_NAME", shared)
    monkeypatch.setattr(cross, "RANDOM_OTHERS", 0)
    seen = []

    def reply(prompt, opts):
        seen.append(prompt)
        return json.dumps({"cross_pairs": []})

    cross.run(Generator(FnLLM(reply)), chunks, given)
    prompt = next(p for p in seen if anchor_text in p.split("Candidates:")[0])
    return prompt.split("Candidates:")[1]


def test_cross_ranks_shared_names_above_shared_sentence_openers(monkeypatch):
    chunks = [
        Chunk("c_0001", "CH 1", 0, "Davenport asked whose ring it was."),
        Chunk("c_0002", "CH 2", 1, "Whose coat was left? Davenport knew."),
    ]
    given = [qa("p3_1", "Whose ring did Davenport find?", "His own", "c_0001", pass_no=3)]
    given.append(qa("p3_2", "Whose coat was left?", "Orme's coat", "c_0002", pass_no=3))
    given += [
        qa(f"p3_{i}", f"Where was Davenport on day {i}?", f"At place {i}", "c_0002", pass_no=3)
        for i in range(3, 8)
    ]
    offered = _candidates_offered(monkeypatch, given, chunks, "Whose ring")
    assert "Davenport on day" in offered and "Whose coat" not in offered


def test_cross_offers_one_candidate_per_distinct_answer(monkeypatch):
    chunks = [
        Chunk("c_0001", "CH 1", 0, "Davenport sat."),
        Chunk("c_0002", "CH 2", 1, "Davenport read."),
    ]
    given = [
        qa("p3_1", "Who sat down?", "Davenport", "c_0001", pass_no=3),
        qa("p3_2", "Who read in the library?", "Davenport", "c_0002", pass_no=3),
        qa("p3_3", "Who was in the library?", "Davenport", "c_0002", pass_no=3),
    ]
    offered = _candidates_offered(monkeypatch, given, chunks, "Who sat down", shared=12)
    assert offered.count("A: Davenport") == 1


def fix_llm(rewrite, problem="'she' has no name"):
    prompts = []

    def reply(prompt, opts):
        if "is_self_contained" in prompt:
            return json.dumps({"problem": problem, "is_self_contained": "Hale" in prompt})
        prompts.append(prompt)
        return json.dumps({"question": rewrite[0], "answer": rewrite[1]})

    return FnLLM(reply), prompts


def test_fix_prompt_carries_the_check_reason_and_the_text_before_the_source():
    llm, prompts = fix_llm(("Who did Hale help?", "Orme"))
    given = [qa("p1_000001", "Who did she help?", "Orme", "c_0002")]
    out = verify.run(Generator(llm), CHUNKS, given)
    assert [r.question for r in out] == ["Who did Hale help?"]
    assert "'she' has no name" in prompts[0]
    assert "Hale found a key." in prompts[0].split("Earlier text")[1]


def test_fix_that_invents_a_name_is_dropped():
    llm, _ = fix_llm(("Who did Tommy Larcher help?", "Orme"))
    given = [qa("p1_000001", "Who did she help?", "Orme", "c_0002")]
    assert verify.run(Generator(llm), CHUNKS, given) == []
    assert llm.calls == 2  # one check, one fix; the invented name ends the pair


def test_invented_names_are_capitalised_words_absent_from_the_allowed_text():
    assert (
        verify.invented_names("Who did Hale help?", "Orme", "Hale opened a door for Orme.") == set()
    )
    assert verify.invented_names("Who did Hale help?", "Tommy", "Hale opened a door for Orme.") == {
        "tommy"
    }

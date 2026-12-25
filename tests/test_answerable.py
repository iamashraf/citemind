import json

import pytest

from citemind.generate import answerable, decline
from citemind.generate.generator import Generator
from citemind.generate.records import read_qa
from citemind.heldout import snapshot_hash
from fakes import FnLLM

DOC = "# Fees\n\nThe late fee is 12 pounds. Card fees apply to the Everyday account.\n"


def bundle(tmp_path, extra=None):
    root = tmp_path / "bundle"
    (root / "fees").mkdir(parents=True)
    (root / "fees" / "cards.md").write_text("---\ntype: Fee\n---\n" + DOC)
    (root / "index.md").write_text("# Index\n\n- [Cards](fees/cards.md)\n")
    for rel, text in (extra or {}).items():
        (root / rel).write_text(text)
    return root


def model(questions):
    """Every pass gets a plausible reply; pass 1 returns the given question list."""

    def reply(prompt, opts):
        if "is_self_contained" in prompt:
            return json.dumps({"problem": "none", "is_self_contained": True})
        if "entity-surfacing" in prompt:
            return json.dumps({"entity_pairs": []})
        if "Below are numbered" in prompt:
            return json.dumps({"merged_pairs": []})
        if "anchor question" in prompt:
            return json.dumps({"cross_pairs": []})
        pairs = [{"question": q, "answer": a} for q, a in questions]
        return json.dumps({"facts": ["f"], "qa_pairs": pairs})

    return reply


def go(tmp_path, questions, held=None, expect=None, stats=None, root=None):
    root = root or bundle(tmp_path)
    stats = {} if stats is None else stats
    gen = Generator(decline.Counted(FnLLM(model(questions)), stats))
    return answerable.run(
        gen, root, tmp_path / "out", held or {}, 1000, 100, expect or snapshot_hash(root), stats
    )


def test_pairs_are_written_with_a_record_and_no_index_chunks(tmp_path):
    record = go(tmp_path, [("What is the late fee on the Everyday account?", "12 pounds")])
    pairs = read_qa(tmp_path / "out" / "answerable.jsonl")
    assert [p.answer for p in pairs] == ["12 pounds"]
    assert record["snapshot_hash"] == snapshot_hash(tmp_path / "bundle")
    assert record["indexes_skipped"] == 1 and record["chunks"] == 1
    assert record["by_type"] and record["max_prompt_tokens"] > 0 and record["calls"] > 0
    chunk_text = (tmp_path / "out" / "docs" / "fees" / "cards.md").read_text()
    assert "type: Fee" not in chunk_text  # front matter is not generated from


def test_a_pair_that_repeats_a_held_out_question_is_dropped_and_counted(tmp_path):
    held = {"tune.jsonl": ["What is the late fee on the Everyday account?"]}
    record = go(tmp_path, [("What is the late fee on the Everyday account?", "12 pounds")], held)
    assert record["kept"] == 0 and record["removed_by_heldout"] == {"tune.jsonl": 1}


def test_a_pair_naming_something_outside_the_bundle_is_dropped(tmp_path):
    leak = ("What is the late fee on the Orbit Saver account?", "12 pounds")
    record = go(tmp_path, [leak, ("What is the late fee on the Everyday account?", "12 pounds")])
    assert record["kept"] == 1 and record["removed_outside_bundle"] == 1
    assert record["outside_names"] == {"Orbit": 1, "Saver": 1}


def test_outside_names_ignores_sentence_starts_and_bundle_words():
    vocab = {"the", "late", "fee", "everyday", "account", "is"}
    assert answerable.outside_names("The fee is 12. Late fees apply.", vocab) == set()
    assert answerable.outside_names("Is the Vela fee low? Yes. Orbit is.", vocab) == {"Vela"}


def test_a_changed_snapshot_is_refused(tmp_path):
    with pytest.raises(ValueError, match="snapshot"):
        go(tmp_path, [], expect="0" * 64)


def test_a_prompt_over_the_limit_stops_the_run(tmp_path):
    root = bundle(tmp_path, {"fees/big.md": "# Big\n\n" + "word " * 30000})
    with pytest.raises(decline.PromptTooLong):
        go(tmp_path, [("Q?", "a")], root=root)


def test_pre_verify_keeps_an_even_spread_of_the_extracted_pairs(tmp_path):
    from citemind.generate.records import QA, QAType, write_qa

    pairs = [QA(f"p{i}", f"q{i}", "a", QAType.DIRECT, [], 1) for i in range(100)]
    write_qa(tmp_path / "pass1.jsonl", pairs)
    assert answerable.trim_extracted(tmp_path, None) == []
    note = answerable.trim_extracted(tmp_path, 10)
    kept = read_qa(tmp_path / "pass1.jsonl")
    assert [p.id for p in kept] == [f"p{i}" for i in range(0, 100, 10)]
    assert len(read_qa(tmp_path / "pass1.full.jsonl")) == 100 and "100" in note[0]

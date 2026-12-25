import json

import pytest

from citemind.eval_questions import NOT_STATED
from citemind.generate import decline
from citemind.generate.generator import Generator
from citemind.generate.records import QAType, read_qa
from citemind.heldout import snapshot_hash
from fakes import FnLLM

DOCS = {
    "fees/cards.md": "Card fees. The late fee is 12 pounds. " * 40,
    "fees/accounts.md": "Account fees. The monthly fee is 5 pounds. " * 30,
    "guides/app.md": "App guide. Reset your login in the app. " * 20,
    "guides/hours.md": "Opening hours. Phone lines open at 8am. " * 20,
}


PIECES = decline.parts(DOCS, 600)


def llm_for(asked, answered=()):
    """Questions near-misses by document; verdicts say "answered" for any question in answered."""

    def reply(prompt, opts):
        if "Passage:" in prompt:
            return json.dumps(
                {"questions": ["What is the Student fee?", "Does Barclays offer travel insurance?"]}
            )
        ids = [
            line.split(":")[0]
            for line in prompt.splitlines()
            if line.startswith("q") and ":" in line
        ]
        asked.append(prompt)
        qs = {
            line.split(":")[0]: line.split(":", 1)[1]
            for line in prompt.splitlines()
            if line.startswith("q")
        }
        verdicts = [{"id": i, "answered": any(a in qs[i] for a in answered)} for i in ids]
        return json.dumps({"verdicts": verdicts})

    return FnLLM(reply)


def test_check_prompt_counts_before_the_call_and_fails_over_the_limit():
    assert decline.check_prompt("word " * 100) < 200
    with pytest.raises(decline.PromptTooLong):
        decline.check_prompt("word " * 20000)
    assert decline.prompt_tokens("x" * 3000) >= 1000  # characters count too, not only words


def test_parts_pack_whole_documents_within_the_budget():
    budget = max(decline.prompt_tokens(t) for t in DOCS.values()) * 2
    out = decline.parts(DOCS, budget)
    assert len(out) >= 2
    assert sorted(n for p in out for n in p) == sorted(DOCS)  # every document once
    assert all(sum(decline.prompt_tokens(t) for t in p.values()) <= budget for p in out)
    assert decline.parts(DOCS, budget) == out  # deterministic
    with pytest.raises(decline.PromptTooLong):
        decline.parts(DOCS, 10)  # one document alone is over the budget


def test_front_matter_is_not_part_of_the_documents():
    assert decline.strip_front_matter("---\ntype: Fee\n---\n# Fees\nbody") == "# Fees\nbody"
    assert decline.strip_front_matter("# no front matter") == "# no front matter"


def test_a_question_is_kept_only_if_every_part_says_not_answered():
    asked = []
    gen = Generator(llm_for(asked, answered=("limit",)))
    kept, rejected = decline.verify(
        gen,
        PIECES,
        ["What is the Student fee?", "What is the Student limit?"],
        {},
    )
    assert kept == ["What is the Student fee?"] and rejected == ["What is the Student limit?"]
    assert len(PIECES) >= 2 and len(asked) == len(PIECES)  # one call per part for one batch


def test_a_verdict_missing_for_an_id_means_unverified_not_kept():
    llm = FnLLM(lambda p, o: json.dumps({"verdicts": [{"id": "q1", "answered": False}]}))
    kept, rejected = decline.verify(Generator(llm, tries=2), PIECES, ["a?", "b?"], {})
    assert kept == [] and rejected == ["a?", "b?"]


def test_verify_fails_loudly_when_a_half_cannot_fit():
    huge = {"a.md": "word " * 40000, "b.md": "word " * 40000}
    with pytest.raises(decline.PromptTooLong):
        decline.verify(Generator(llm_for([])), decline.parts(huge, 10**9), ["q?"], {})


def test_run_writes_pairs_and_a_record_with_the_snapshot_hash(tmp_path):
    bundle = tmp_path / "bundle"
    for rel, text in DOCS.items():
        (bundle / rel).parent.mkdir(parents=True, exist_ok=True)
        (bundle / rel).write_text(text)
    held = {"tune.jsonl": ["What is the Student fee?"]}  # the first generated question is held out
    record = decline.run(
        Generator(llm_for([])), bundle, tmp_path / "out", held, 2, snapshot_hash(bundle)
    )
    pairs = read_qa(tmp_path / "out" / "decline.jsonl")
    assert pairs and all(p.answer == NOT_STATED and p.type == QAType.DECLINE for p in pairs)
    assert not any(p.question == "What is the Student fee?" for p in pairs)
    assert record["snapshot_hash"] == snapshot_hash(bundle)
    assert record["removed_by_heldout"] == {"tune.jsonl": 1}  # questions are deduplicated first
    assert record["max_prompt_tokens"] > 0
    assert json.loads((tmp_path / "out" / "record.json").read_text()) == record


def test_run_refuses_a_bundle_whose_hash_changed(tmp_path):
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "index.md").write_text("x")
    with pytest.raises(ValueError, match="snapshot"):
        decline.run(Generator(llm_for([])), tmp_path / "bundle", tmp_path / "out", {}, 1, "0" * 64)


def test_filters_drop_duplicates_dev_products_and_rate_asks_about_documented_products(tmp_path):
    docs = {
        "a.md": "The Fixed Rate Mortgage has a rate.",
        "b.md": "The Rewards Credit Card pays cashback.",
    }
    dev = tmp_path / "dev.jsonl"
    dev.write_text('{"question": "Is there a Student account fee?", "must_decline": true}\n')
    qs = [
        "Does Synapse offer a Gold travel card?",
        "Does Synapse offer a Gold travel card",  # near duplicate
        "What is the fee for a Student account?",  # dev-set product
        "What is the interest rate on the Fixed Rate Mortgage in 2030?",  # documented, rate ask
        "How do I close the Rewards Credit Card?",  # documented, no rate ask: stays for verify
    ]
    kept, drops = decline.filter_questions(qs, docs, dev)
    assert kept == [qs[0], qs[4]]
    assert drops == {"near_duplicate": 1, "dev_set_product": 1, "documented_product_rate_ask": 1}


BUNDLE = {
    "fees.md": "The Fixed Rate Mortgage has a rate.\n\nThe card fee is 5 pounds.",
    "x.md": "Open in branch.",
}


def test_rule_a_finds_names_years_and_money_the_bundle_never_uses():
    assert decline.absent_entities("What is the fee for the Gold card in 2031?", BUNDLE) == [
        "2031",
        "Gold",
    ]
    assert decline.absent_entities("What is the card fee of 5 pounds?", BUNDLE) == []
    assert "£500" in decline.absent_entities("Is a £500 fee charged?", BUNDLE)


def test_rule_b_grep_and_excerpts_use_the_key_nouns():
    assert decline.stated_nearby("What is the card fee?", BUNDLE)
    assert not decline.stated_nearby("How do I order a chequebook?", BUNDLE)
    assert list(decline.excerpts("card fee amount", BUNDLE, 1)) == ["fees.md #1"]

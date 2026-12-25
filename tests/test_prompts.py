"""The generation prompts name nothing: examples use placeholders, so no example can leak."""

import re
from pathlib import Path

PROMPTS = sorted(Path("prompts").glob("gen_*.txt"))
ALLOWED = {"JSON", "Which", "What"}  # question words the prompts tell the model to start with


def mid_sentence_names(text: str) -> set[str]:
    out = set()
    for line in text.splitlines():
        prev = ""
        for token in line.split():
            word = token.strip("(\"'.,:;?!*")
            ended = re.search(r"[.!?:][\"')]*$", prev) or re.fullmatch(r"-|\*|\d+[.)]", prev)
            if prev and not ended and re.fullmatch(r"[A-Z][a-z]+", word):
                out.add(word)
            prev = token
    return out - ALLOWED


def test_the_checker_finds_a_named_example():
    assert mid_sentence_names("The fee for the Orbit Saver account is low.") == {"Orbit", "Saver"}
    assert mid_sentence_names("Write it. Then read it.\nThe fee is <amount>.") == set()


def test_no_generation_prompt_names_anything():
    assert PROMPTS
    found = {p.name: names for p in PROMPTS if (names := mid_sentence_names(p.read_text()))}
    assert not found, found

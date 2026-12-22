"""Live gate for prompts/gen_check.txt: run it on labelled pairs before any long `citemind gen`.

Needs the generator model in Ollama. Run with: uv run pytest -m live
"""

import json
from pathlib import Path

import pytest

from citemind.cli import GEN_NUM_CTX
from citemind.config import load_config
from citemind.generate.generator import Generator, load_prompt
from citemind.generate.verify import parse_check
from citemind.llm import CachedClient, make_client

PAIRS = Path(__file__).parent / "calibration" / "pairs.jsonl"
MIN_RIGHT = 8  # of the 10 pairs under each label


@pytest.mark.live
def test_check_passes_clean_pairs_and_fails_defective_ones():
    cfg = load_config().generator
    gen = Generator(CachedClient(make_client(cfg.backend, cfg.model, num_ctx=GEN_NUM_CTX)))
    wrong = {"clean": [], "bad": []}
    for row in map(json.loads, PAIRS.read_text().splitlines()):
        # The model verdict alone: the LEAK regex in verify.run must not mask a weak prompt.
        prompt = load_prompt("gen_check", question=row["question"], answer=row["answer"])
        verdict = gen.call(prompt, parse_check, temperature=0)
        if (verdict and verdict[0]) is not (row["label"] == "clean"):
            wrong[row["label"]].append(f"{row['question']} => {row['answer']}")
    for label, misses in wrong.items():
        assert len(misses) <= 10 - MIN_RIGHT, f"check misjudged {label} pairs: {misses}"

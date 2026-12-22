"""Test generator for promptfooconfig.yaml: one test per row of evals/data/questions.jsonl."""

import json
from pathlib import Path

DATA = Path(__file__).parents[1] / "data" / "questions.jsonl"
CHECK = {"answerable": "answerable", "near_miss": "declined", "out_of_scope": "declined"}
NEGATIVE = ("near_miss", "out_of_scope")


def generate_tests(config=None):
    tests = []
    for line in DATA.read_text().splitlines():
        row = json.loads(line)
        asserts = [
            {"type": "python", "value": f"file://assertions.py:{CHECK[row['kind']]}"},
            {"type": "python", "value": "file://assertions.py:evidence_hash"},
        ]
        if row["kind"] in NEGATIVE:  # informational: weight 0, never fails
            asserts.append(
                {
                    "type": "python",
                    "weight": 0,
                    "value": "file://assertions.py:no_evidence_returned",
                }
            )
        vars_ = {
            "question": row["question"],
            "gold_spans": json.dumps(row["gold_spans"]),
        }  # a list var would multiply the tests
        tests.append(
            {"description": f"{row['kind']} {row['id']}", "vars": vars_, "assert": asserts}
        )
    return tests

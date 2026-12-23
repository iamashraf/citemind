"""Build evals/data/questions.jsonl from the tune questions plus the hand-written paraphrases.

Run from the repo root: uv run python evals/build_dataset.py. Never reads the held-out set:
calibrate.load_questions refuses it.
"""

import json
import re
from pathlib import Path

from curation import curate
from paraphrases import ANSWERABLE, NEAR_MISS, OUT_OF_SCOPE

from citemind.config import DEFAULT_PATH, load_config
from citemind.provider.calibrate import LABELS, TUNE_PATH, load_questions
from citemind.provider.snapshot import read_folder
from citemind.provider.spans import normalise, split_spans

OUT = Path(__file__).parent / "data" / "questions.jsonl"
NEAR_DUPLICATE = 0.5  # token Jaccard with a tune question: at or above, a paraphrase is dropped


def key(span) -> str:
    return f"{span.doc_id}#s{span.n}"


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def build(corpus: Path, tune: Path) -> tuple[list[dict], dict]:
    records, _ = read_folder(corpus)
    spans = [
        s
        for r in records
        for s in split_spans(r)
        if s.labels and s.labels <= LABELS and not s.superseded_by
    ]
    succ = {r.id: r.superseded_by for r in records if r.superseded_by}
    rows, seen = [], set()
    info = {"dropped_no_gold_span": 0, "dropped_no_gold_in_docs": 0, "narrowed_rows": 0,
            "remapped_superseded_rows": 0, "dropped_near_duplicate_paraphrases": 0}  # fmt: skip
    tune_tokens = []
    for q in load_questions(tune):
        text = " ".join(q["question"].lower().split())
        seen.add(text)
        tune_tokens.append(tokens(text))
        if not q["must_contain"]:
            kind = q["kind"] if q["kind"] in ("near_miss", "out_of_scope") else None
            if kind:
                rows.append(
                    {"id": q["id"], "kind": kind, "source": "tune", "question": q["question"],
                     "gold_docs": [], "gold_spans": [], "near_doc": q["near_doc"]}
                )  # fmt: skip
            continue
        needles = [normalise(t).casefold() for t in q["must_contain"]]
        holds = [s for s in spans if all(n in normalise(s.text).casefold() for n in needles)]
        if not holds:
            info["dropped_no_gold_span"] += 1  # no visible span holds the answer: not answerable
            continue
        # a superseded gold doc maps to the document that replaced it: only that one is ranked
        docs = sorted({succ.get(d, d) for d in q["docs"]})
        info["remapped_superseded_rows"] += docs != sorted(q["docs"])
        gold = [key(s) for s in holds if s.doc_id in docs]  # the gold span lives in a gold doc
        if not gold:
            info["dropped_no_gold_in_docs"] += 1
            continue
        info["narrowed_rows"] += len(gold) < len(holds)
        rows.append(
            {"id": q["id"], "kind": "answerable", "source": "tune", "question": q["question"],
             "tune_kind": q["kind"], "gold_docs": sorted({g.rsplit("#", 1)[0] for g in gold}),
             "gold_spans": gold, "near_doc": None}
        )  # fmt: skip
    para = []
    for i, (question, doc, heading) in enumerate(ANSWERABLE, 1):
        hit = [
            s for s in spans if s.doc_id == doc and s.heading_path and s.heading_path[-1] == heading
        ]
        if len(hit) != 1:
            raise ValueError(
                f"paraphrase {question!r}: {len(hit)} sections match {doc} / {heading}"
            )
        para.append(("answerable", f"p-ans-{i:02}", question, [doc], [key(hit[0])], None))
    para += [("near_miss", f"p-nm-{i:02}", q, [], [], d) for i, (q, d) in enumerate(NEAR_MISS, 1)]
    para += [
        ("out_of_scope", f"p-oos-{i:02}", q, [], [], None) for i, q in enumerate(OUT_OF_SCOPE, 1)
    ]
    if dups := [p[2] for p in para if " ".join(p[2].lower().split()) in seen]:
        raise ValueError(f"paraphrases duplicate tune questions: {dups}")
    for kind, id_, question, docs, gold, near in para:
        q = tokens(question)
        if any(len(q & t) / len(q | t) >= NEAR_DUPLICATE for t in tune_tokens):
            info["dropped_near_duplicate_paraphrases"] += 1
            continue
        rows.append(
            {"id": id_, "kind": kind, "source": "paraphrase", "question": question,
             "gold_docs": docs, "gold_spans": gold, "near_doc": near}
        )  # fmt: skip
    return curate(rows, spans, key), info


def main() -> None:
    cfg = load_config(DEFAULT_PATH)
    rows, info = build(Path(cfg.corpus.path), TUNE_PATH)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts: dict[str, int] = {}
    for r in rows:
        counts[f"{r['kind']}/{r['source']}"] = counts.get(f"{r['kind']}/{r['source']}", 0) + 1
    print(f"wrote {len(rows)} rows to {OUT}", counts, info)


if __name__ == "__main__":
    main()

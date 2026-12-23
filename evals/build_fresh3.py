"""Build evals/data/fresh3.jsonl from the hand-written tables in evals/data/fresh3_src/*.tsv.

Run from the repo root: uv run python evals/build_fresh3.py. Each row is checked against the corpus:
an answerable needle must be in a span of its document, a near_miss absent term must not be in its
document (a product the bank does not offer: not in any visible document), and a past_period needle
must be in the superseded edition and not in the edition that replaced it. A failed check stops
the build. Gold spans are every visible span that holds the needles, so a fact repeated in a guide
and a fee table counts for both.
"""

import json
from pathlib import Path

from curation import holding

from citemind.config import DEFAULT_PATH, load_config
from citemind.provider.calibrate import LABELS
from citemind.provider.snapshot import read_folder
from citemind.provider.spans import normalise, split_spans

SRC = Path(__file__).parent / "data" / "fresh3_src"
OUT = Path(__file__).parent / "data" / "fresh3.jsonl"
SUBTYPES = {
    "near_miss": {"qualifier_missing", "unknown_product", "other"},
    "out_of_scope": {"own_account", "other_bank", "general"},
}
SPLIT = " || "  # between the needles or absent terms of one table cell
ALSO_SPLIT = " ;; "  # between sets of needles in the "also" cell


def table(name: str, width: int) -> list[list[str]]:
    rows = []
    for n, line in enumerate((SRC / f"{name}.tsv").read_text().splitlines(), 1):
        if line.strip() and not line.startswith("#"):
            cells = line.split("\t")
            if len(cells) != width:
                raise ValueError(f"{name}.tsv line {n}: {len(cells)} cells, want {width}")
            rows.append(cells)
    return rows


def flat(spans) -> str:
    return normalise(" ".join(" ".join([*s.heading_path, s.text]) for s in spans)).casefold()


def key(span) -> str:
    return f"{span.doc_id}#s{span.n}"


def build(corpus: Path) -> list[dict]:
    records, _ = read_folder(corpus)
    every = {r.id: split_spans(r) for r in records}
    successor = {r.id: r.superseded_by for r in records if r.superseded_by}
    visible = [s for sp in every.values() for s in sp if s.labels and s.labels <= LABELS]
    visible = [s for s in visible if not s.superseded_by]
    by_doc = {d: [s for s in visible if s.doc_id == d] for d in every}
    rows, problems = [], []

    def add(kind: str, prefix: str, question: str, **fields) -> None:
        rows.append({"id": f"f3-{prefix}-{sum(r['kind'] == kind for r in rows) + 1:03}",
                     "kind": kind, "source": "fresh3", "question": question, **fields})  # fmt: skip

    for doc, question, needles, also in table("answerable", 4):
        needles = needles.split(SPLIT)
        # the same fact stated in another document: each ";;" part is one set of needles
        sets = [needles] + [p.split(SPLIT) for p in also.split(ALSO_SPLIT) if p]
        if not all(holding(visible, need) for need in sets):
            raise ValueError(f"answerable {question!r}: a needle set matches no span")
        gold = sorted({key(s) for need in sets for s in holding(visible, need)})
        if not holding(by_doc.get(doc, []), needles):
            raise ValueError(f"answerable {question!r}: {needles} not in {doc}")
        add("answerable", "a", question, must_contain=needles, near_doc=None, gold_spans=gold,
            gold_docs=sorted({g.rsplit("#", 1)[0] for g in gold}))  # fmt: skip
    for sub, doc, question, absent in table("near_miss", 4):
        if sub not in SUBTYPES["near_miss"] or doc not in by_doc:
            raise ValueError(f"near_miss {question!r}: bad subtype or document")
        text = flat(by_doc[doc] if sub == "qualifier_missing" else visible)
        if found := [t for t in absent.split(SPLIT) if normalise(t).casefold() in text]:
            problems.append(f"near_miss {question!r}: the corpus has {found}")
        add("near_miss", "n", question, subtype=sub, near_doc=doc, gold_spans=[], gold_docs=[],
            absent=absent.split(SPLIT))  # fmt: skip
    for sub, question in table("out_of_scope", 2):
        if sub not in SUBTYPES["out_of_scope"]:
            raise ValueError(f"out_of_scope {question!r}: bad subtype {sub}")
        add("out_of_scope", "o", question, subtype=sub, near_doc=None, gold_spans=[], gold_docs=[])
    for doc, question, needles in table("past_period", 3):
        needles = needles.split(SPLIT)
        old, new = every.get(doc), successor.get(doc)
        if not old or not new or holding(by_doc[new], needles) or not holding(old, needles):
            raise ValueError(f"past_period {question!r}: {needles} must be in {doc}, not in {new}")
        add("past_period", "p", question, past_doc=doc, must_contain=needles, near_doc=None,
            past_spans=sorted(key(s) for s in holding(old, needles)), gold_spans=[],
            gold_docs=[])  # fmt: skip
    if problems:
        raise ValueError("\n".join(problems))
    return rows


def main() -> None:
    rows = build(Path(load_config(DEFAULT_PATH).corpus.path))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"wrote {len(rows)} rows to {OUT}", counts)
    for r in rows:
        if r["kind"] == "answerable" and len(r["gold_docs"]) > 1:
            print(f"gold in {len(r['gold_docs'])} documents: {r['id']} {r['gold_spans']}")


if __name__ == "__main__":
    main()

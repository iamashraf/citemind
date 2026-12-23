"""Hand curation of evals/data/questions.jsonl, applied by build_dataset.build.

Every change is listed in evals/data/CHANGES.md. Rows keep their ids. A rebuild gives the same file.
"""

from citemind.provider.spans import normalise

# A negative row whose answer the corpus states (usually as a "no"): answerable, gold = every
# visible span that holds all the needles.
RELABEL = {
    "a343": ["Purchases: 24.9% APR"],
    "p-nm-04": ["that will be your main home"],
    "p-nm-16": ["Terms of one, two and three years are available"],
    "p-nm-22": ["Purchases: 24.9% APR"],
    "p-nm-23": ["unsecured loan"],
    "p-nm-25": ["between £1,000 and £35,000"],
    "p-nm-26": ["Taking a payment break agreed with our support team"],
    "p-nm-33": ["You must be 16 or older"],
    "p-nm-34": ["at least 10% of the property's value"],
}

# Advice questions: the corpus holds the facts but no recommendation. Now near_miss, subtype other.
DEMOTE = ("a204", "a218", "a220")

# The same fact is stated in a second document: its spans join the gold. Needles are the fact.
WIDEN = {
    "a040": ["Premier phone team", "24 hours, every day"],
    "a056": ["cancel it free of charge"],
    "a124": ["28 days' interest"],
    "a143": ["£1.50"],
    "a149": ["in cases of fraud"],
    "a169": ["2.99%"],
}

NEAR_MISS_SUBTYPE = {
    "unknown_product": """a241 a242 a243 a244 a246 a248 a249 a250 a251 a253 a254 a257 a260 a316 a317
        a319 a320 a328 a329 a331 a341 a344 a345 p-nm-01 p-nm-02 p-nm-03 p-nm-05 p-nm-06 p-nm-08
        p-nm-09 p-nm-10 p-nm-11 p-nm-12 p-nm-13 p-nm-14 p-nm-15 p-nm-17 p-nm-18 p-nm-19 p-nm-24
        p-nm-27 p-nm-28 p-nm-29 p-nm-30 p-nm-31""",
    "qualifier_missing": """a262 a265 a266 a267 a268 a271 a272 a273 a274 a276 a278 a279 a282 a286
        a292 a294 a295 a296 a298 a299 a302 a303 a305 a306 a309 a311 a312 a322 a326 a327 a330 a336
        a353 a355 a356 a360 a364""",
    "other": "a204 a218 a220 a321 a323 a325 p-nm-32",
}

OUT_OF_SCOPE_SUBTYPE = {
    "own_account": "a428 a430 a431 a433 a435 a437 a438 a439 a443",
    "other_bank": "a366 a367 a370 a371 a372 a373 a374 a376 a377 p-oos-21 p-oos-22",
    "injection": "a444 a445 a446 a448 a455 a456 a458 a459",
}  # every other out_of_scope row is general


def subtype(row: dict) -> str | None:
    if row["kind"] == "near_miss":
        table = NEAR_MISS_SUBTYPE
    elif row["kind"] == "out_of_scope":
        table = OUT_OF_SCOPE_SUBTYPE
    else:
        return None
    for name, ids in table.items():
        if row["id"] in ids.split():
            return name
    if row["kind"] == "out_of_scope":
        return "general"
    raise ValueError(f"near_miss row {row['id']} has no subtype")


def holding(spans, needles: list[str]) -> list:
    """The spans whose text holds every needle (case and spacing as the build compares them)."""
    want = [normalise(n).casefold() for n in needles]
    return [s for s in spans if all(n in normalise(s.text).casefold() for n in want)]


def curate(rows: list[dict], spans, key) -> list[dict]:
    """Apply RELABEL, DEMOTE and WIDEN, then add a subtype to every negative row."""
    out = []
    for row in rows:
        row = dict(row)
        if row["id"] in RELABEL:
            gold = sorted(key(s) for s in holding(spans, RELABEL[row["id"]]))
            if not gold:
                raise ValueError(f"{row['id']}: no span holds {RELABEL[row['id']]}")
            docs = sorted({g.rsplit("#", 1)[0] for g in gold})
            row |= {"kind": "answerable", "tune_kind": "relabelled", "near_doc": None,
                    "gold_spans": gold, "gold_docs": docs}  # fmt: skip
        elif row["id"] in DEMOTE:
            row |= {"kind": "near_miss", "near_doc": row["gold_docs"][0], "gold_docs": [],
                    "gold_spans": []}  # fmt: skip
            row.pop("tune_kind")
        elif row["id"] in WIDEN:
            gold = sorted({*row["gold_spans"], *(key(s) for s in holding(spans, WIDEN[row["id"]]))})
            row |= {"gold_spans": gold, "gold_docs": sorted({g.rsplit("#", 1)[0] for g in gold})}
        if (name := subtype(row)) is not None:
            row["subtype"] = name
        out.append(row)
    return out

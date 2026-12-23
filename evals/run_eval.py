"""Measure /v1/ground on evals/data/questions.jsonl through a real in-process provider.

  uv run python evals/run_eval.py            nomic-embed-text through Ollama (embeddings only)
  uv run python evals/run_eval.py --fake     deterministic fake embedder, for CI
  uv run python evals/run_eval.py --data evals/data/fresh3.jsonl   fresh3, writes <date>-fresh3.json
  uv run python evals/run_eval.py --serve    start the provider and wait, for promptfoo
  uv run python evals/run_eval.py --answerability   also load provider.answerability (needs Ollama)
  uv run python evals/run_eval.py --no-scope   switch the typed scope guard off (a baseline run)

Reads the thresholds from config.yaml and changes none. Writes evals/results/<date>.json.

Three outcomes per question: none, low_confidence (found, first score under low_confidence_score)
and confident_found. An answerable row is scored on found (either found outcome); a negative row
fails on confident_found, and its found rate (low_confidence included) is reported beside it.
The tune rows are in-sample: min_score and low_confidence_score were calibrated on them. Only the
paraphrase rows are out-of-sample, and the answerable ones were written from section headings, so
they are easier than real questions. In an --answerability run every row is in-sample for the
gate: its final model trained on every corpus document, so even the paraphrase rows are about
documents it saw. The run also reports how many rows nearly repeat a question the build generated.
"""

import argparse
import json
import re
import threading
import time
from dataclasses import replace
from datetime import date
from http.client import HTTPConnection
from operator import itemgetter
from pathlib import Path

import numpy as np
from build_dataset import NEAR_DUPLICATE, tokens
from fake_embedder import FakeEmbedder

from citemind.config import DEFAULT_PATH, Scope, load_config
from citemind.llm import OllamaClient
from citemind.provider.answerability import load_gate
from citemind.provider.server import http
from citemind.provider.server.retriever import SnapshotRetriever
from citemind.provider.snapshot import build_snapshot

HERE = Path(__file__).parent
TOKEN = "eval-token"  # noqa: S105  a throwaway for a server on loopback
FAKE_GATES = (0.15, 0.30)  # min_score, low_confidence_score: arbitrary, the fake is not nomic
EVIDENCE_KEY = re.compile(r"^[^:]+:(.+?)(?:@\d{4}-\d{2}-\d{2})?#s(\d+)$")
SAMPLE = {"tune": "in-sample", "paraphrase": "out-of-sample", "fresh3": "out-of-sample"}
NEGATIVE = ("near_miss", "out_of_scope")  # past_period rows are reported on their own
GATE_SAMPLE = {"tune": "in-sample", "paraphrase": "in-sample (gate)"}  # trained on the document
GENERATED = HERE.parent / "data" / "provider" / "answerability-work" / "questions.json"
BODY = {"labels": ["public", "verified"], "deadline_ms": 2000}


def span_key(evidence_id: str) -> str:
    doc, n = EVIDENCE_KEY.match(evidence_id).groups()
    return f"{doc}#s{n}"


def start(
    fake: bool,
    port: int = 0,
    corpus: Path | None = None,
    answerability: bool = False,
    scope: bool = True,
):
    """The provider on loopback; returns (server, config).

    The answerability gate is off unless asked for, so a plain run stays the dense-only baseline.
    The scope guard runs as configured (on by default) unless scope is False.
    """
    cfg = load_config(DEFAULT_PATH)
    p = replace(cfg.provider, port=port)
    if not scope:
        p = replace(p, scope=Scope(enabled=False))
    if not answerability:
        p = replace(p, answerability=None)
    embedder = FakeEmbedder() if fake else OllamaClient(cfg.rag.embedding_model)
    if fake:
        p = replace(p, min_score=FAKE_GATES[0], low_confidence_score=FAKE_GATES[1])
    snapshot = build_snapshot(corpus or Path(cfg.corpus.path), embedder)
    retriever = SnapshotRetriever(snapshot, embedder, p.name, p.scope)
    server = http.make_server(p, retriever, TOKEN, gate=load_gate(p))
    threading.Thread(target=lambda: server.serve_forever(0.05), daemon=True).start()
    return server, p


def ground(port: int, query: str) -> tuple[dict, float]:
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/ground", json.dumps({**BODY, "query": query}), headers)
        resp = conn.getresponse()
        reply = json.loads(resp.read())
    finally:
        conn.close()
    return {**reply, "http": resp.status}, (time.perf_counter() - t0) * 1000


def score(row: dict, reply: dict, ms: float) -> dict:
    found = reply.get("status") == "found"
    low = found and bool(reply.get("low_confidence"))
    keys = [span_key(e["id"]) for e in reply.get("evidence", [])]
    gold = set(row["gold_spans"])
    docs = [k.rsplit("#", 1)[0] for k in keys]
    return {
        "id": row["id"], "kind": row["kind"], "source": row["source"],
        "subtype": row.get("subtype"), "ms": ms,
        "http": reply["http"], "status": reply.get("status"), "reason": reply.get("reason"),
        "notes": reply.get("notes", []),
        "found": found, "low_confidence": low,
        "outcome": ("low_confidence" if low else "confident_found") if found else "none",
        "top_score": reply["evidence"][0]["score"] if found else None,
        "recall3": bool(gold & set(keys[:3])), "recall5": bool(gold & set(keys[:5])),
        "doc1": bool(docs and docs[0] in row["gold_docs"]),
    }  # fmt: skip


def rate(rows: list[dict], f) -> float:
    return round(sum(f(r) for r in rows) / len(rows), 3)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k of n at 95%: honest at small n and at the 0 and 1 ends."""
    if not n:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(float(max(centre - half, 0.0)), 3), round(float(min(centre + half, 1.0)), 3)


def interval(rows: list[dict], f) -> list[float]:
    return list(wilson(sum(bool(f(r)) for r in rows), len(rows)))


def is_confident(r: dict) -> bool:
    return r["found"] and not r["low_confidence"]


def summarise(scored: list[dict], sample: dict = SAMPLE) -> dict:
    """Groups: kind, kind/source and kind:subtype. A group of one source takes its sample."""
    groups: dict[str, list[dict]] = {}
    for s in scored:
        names = [s["kind"], f"{s['kind']}/{s['source']}"]
        names += [f"{s['kind']}:{s['subtype']}"] if s.get("subtype") else []
        for name in names:
            groups.setdefault(name, []).append(s)
    out = {}
    for name, rows in sorted(groups.items()):
        ms = [r["ms"] for r in rows]
        sources = {r["source"] for r in rows}
        out[name] = {
            "sample": sample.get(next(iter(sources)), "mixed") if len(sources) == 1 else "mixed",
            "n": len(rows),
            "found": rate(rows, itemgetter("found")),
            "found_ci": interval(rows, itemgetter("found")),
            "low_confidence": rate(rows, itemgetter("low_confidence")),
            "confident_found": rate(rows, is_confident),
            "confident_found_ci": interval(rows, is_confident),
            "p50_ms": round(float(np.percentile(ms, 50)), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1),
        }  # fmt: skip
        if name.startswith("answerable"):
            for key, field in (
                ("recall@3", "recall3"),
                ("recall@5", "recall5"),
                ("right_doc@1", "doc1"),
            ):
                get = itemgetter(field)
                out[name] |= {key: rate(rows, get), f"{key}_ci": interval(rows, get)}
    return out


def negatives_line(scored: list[dict]) -> str:
    """Negatives: promptfoo passes none and low_confidence, so say how they split."""
    neg = [s for s in scored if s["kind"] in NEGATIVE]
    n = len(neg) or 1
    counts = {o: sum(s["outcome"] == o for s in neg) for o in ("none", "low_confidence")}
    confident = len(neg) - sum(counts.values())
    return (
        f"negatives n={len(neg)}: no_evidence_returned {counts['none']}/{n}, "
        f"low_confidence evidence returned {counts['low_confidence']}/{n}, "
        f"confident_found {confident}/{n} (promptfoo declined passes the first two)"
    )


def overlap(rows: list[dict], generated: list[dict]) -> dict:
    """Eval rows within NEAR_DUPLICATE token Jaccard of a question the build generated."""
    made = [tokens(g["q"]) for g in generated]
    asked = [t for t in (tokens(r["question"]) for r in rows) if t]
    near = sum(any(len(t & m) / len(t | m) >= NEAR_DUPLICATE for m in made if m) for t in asked)
    return {"eval_rows": len(rows), "near_duplicate": near, "generated": len(made)}


def table(groups: dict, gate: bool = False) -> str:
    cols = ["n", "found", "lowconf", "confid", "r@3", "r@5", "doc@1", "p50ms", "p95ms"]
    head = f"{'group':<46}" + "".join(f"{c:>8}" for c in cols) + "  found 95% CI"
    lines = [head]
    if gate:
        lines.insert(0, "every row is in-sample for the gate (document level): it trained on all")
    # out-of-sample first: the headline is the paraphrase rows, the tune rows are in-sample
    order = sorted(groups, key=lambda n: (groups[n]["sample"] != "out-of-sample", n))
    for name in order:
        g = groups[name]
        keys = ("n", "found", "low_confidence", "confident_found", "recall@3", "recall@5")
        keys += ("right_doc@1", "p50_ms", "p95_ms")
        cells = "".join(f"{g.get(k, '-'):>8}" for k in keys)
        lines.append(f"{name + ' [' + g['sample'] + ']':<46}{cells}  {g['found_ci']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="fake embedder, no Ollama")
    ap.add_argument("--serve", type=int, nargs="?", const=8443, metavar="PORT")
    ap.add_argument("--answerability", action="store_true", help="load the configured gate")
    ap.add_argument("--generated", type=Path, default=GENERATED, help="the build's questions.json")
    ap.add_argument("--data", type=Path, default=HERE / "data" / "questions.jsonl")
    ap.add_argument("--no-scope", action="store_true", help="switch the typed scope guard off")
    args = ap.parse_args()
    if args.answerability and (args.fake or not load_config(DEFAULT_PATH).provider.answerability):
        ap.error("--answerability needs provider.answerability in config.yaml and no --fake")
    server, p = start(
        args.fake, args.serve or 0, answerability=args.answerability, scope=not args.no_scope
    )
    if args.serve:
        print(f"serving on http://127.0.0.1:{server.server_port} token={TOKEN} (ctrl-c to stop)")
        threading.Event().wait()
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line]
    try:
        scored = [score(r, *ground(server.server_port, r["question"])) for r in rows]
    finally:
        server.shutdown()
        server.server_close()
        if server.gate:
            server.gate.close()
    groups = summarise(scored, GATE_SAMPLE if args.answerability else SAMPLE)
    made = None
    if args.answerability and args.generated.is_file():
        made = overlap(rows, json.loads(args.generated.read_text()))
    result = {
        "date": date.today().isoformat(), "embedder": "fake" if args.fake else "nomic-embed-text",
        "min_score": p.min_score, "low_confidence_score": p.low_confidence_score,
        "min_logit": p.answerability.min_logit if p.answerability else None,
        "scope": p.scope.actions if p.scope.enabled else None,
        "note": (
            "every row is in-sample for the gate (it trained on all corpus documents); "
            "min_score and low_confidence_score are in-sample on the tune rows"
            if args.answerability
            else "tune rows are in-sample; only the paraphrase rows are out-of-sample"
        ),
        "generated_overlap": made, "groups": groups, "questions": scored,
    }  # fmt: skip
    tag = "-fake" if args.fake else "-answerability" if args.answerability else ""
    tag += "-noscope" if args.no_scope else ""
    stem = "" if args.data.stem == "questions" else f"-{args.data.stem}"
    out = HERE / "results" / f"{result['date']}{stem}{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(
        "answerable: scored on found (confid = found without low_confidence); "
        "near_miss and out_of_scope: FAIL = confid, found includes low_confidence"
    )
    gates = f"min_score={p.min_score} low_confidence_score={p.low_confidence_score}"
    gates += f" min_logit={result['min_logit']}"
    print(table(groups, args.answerability), f"\n{negatives_line(scored)}\n{gates}")
    if made:
        print(f"eval rows that nearly repeat a generated question: {made}")
    elif args.answerability:
        print(f"no generated questions at {args.generated}: overlap not checked")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

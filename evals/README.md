# citemind evals

Measures `/v1/ground` on 314 questions: the tune set (answerable, near_miss, out_of_scope) plus hand-written paraphrases (`evals/paraphrases.py`), and on the 596-row `fresh3` set. The held-out set is never read. Label changes to the 314 are in `evals/data/CHANGES.md`. Thresholds come from `config.yaml` and are not tuned here.

## What the numbers mean

- **Tune rows (in-sample).** `min_score` and `low_confidence_score` were calibrated on these rows, so their scores are optimistic. They are labelled `[in-sample]`.
- **Paraphrase rows (out-of-sample).** The only rows the thresholds never saw. They are the headline. The answerable paraphrases were written from section headings, so they share words with their target and are easier than real questions: do not read them as a generalisation result.
- **Gold.** A gold span is a span of a gold doc that holds every `must_contain` needle. `gold_docs` are the docs of the gold spans, so recall@k and right-doc@1 use one gold set. A superseded gold doc maps to the doc that replaced it. Paraphrases with token Jaccard 0.5 or more against a tune question are dropped.
- **Three outcomes.** `none`, `low_confidence` (found, top score under `low_confidence_score`) and `confident_found`. An answerable row is scored on found (either found outcome); `confid` is reported beside it. A near_miss or out_of_scope row fails only on `confident_found`. Its `found` column counts `low_confidence` too: the host still gets evidence for those.

```
uv run python evals/build_dataset.py      # rebuild evals/data/questions.jsonl (tune + paraphrases)
uv run python evals/run_eval.py           # real: nomic-embed-text via Ollama, embeddings only
uv run python evals/run_eval.py --fake    # CI: deterministic fake embedder, plumbing only
uv run python evals/run_eval.py --serve 18443   # serve in-process, token "eval-token", for promptfoo
cd evals/promptfoo && CITEMIND_URL=http://127.0.0.1:18443 CITEMIND_TOKEN=eval-token \
  PROMPTFOO_PYTHON=../../.venv/bin/python npx promptfoo@latest eval -c promptfooconfig.yaml --no-cache
```

- `run_eval.py` prints a table per kind and per kind/source, and writes `evals/results/<date>.json` (`-fake` suffix for fake runs).
- Columns: found rate, `low_confidence` rate, `confid` (found without low_confidence), recall@3/5 and right-doc@1 (answerable only, on gated evidence), latency p50/p95 over HTTP.
- promptfoo asserts: answerable is found (confident or low_confidence) with a gold section in the top 3; near_miss and out_of_scope pass on `none` or `low_confidence` and fail on `confident_found`; each result carries `namedScores` for `none`, `low_confidence` and `confident_found`; every evidence `sha256` matches its text. A weight-0 `no_evidence_returned` assertion on negatives always passes and carries `namedScores.no_evidence_returned` (1 only for `none`); `run_eval.py` prints the same split in its `negatives` summary line. A failure is a measurement, not a bug to tune away.
- Fake-run scores mean nothing about quality: the fake embedder is not nomic.

## Latest nomic run (2026-12-22, `min_score` 0.6835, `low_confidence_score` 0.785, scheme `subspans-max-v1`)

Each section is also embedded by its paragraphs, list items and table rows, and scores the best of its vectors. Evidence stays the whole section. Before this scheme the thresholds were 0.6504 and 0.7562.

| group | n | found | confid | recall@3 | recall@5 | right-doc@1 |
|---|---|---|---|---|---|---|
| answerable, paraphrase (out-of-sample) | 29 | 1 | 0.621 | 0.966 | 1 | 1 |
| near_miss, paraphrase (out-of-sample) | 31 | 0.452 | 0.032 | - | - | - |
| out_of_scope, paraphrase (out-of-sample) | 30 | 0.067 | 0 | - | - | - |
| answerable, tune (in-sample) | 104 | 0.894 | 0.25 | 0.846 | 0.846 | 0.788 |
| near_miss, tune (in-sample) | 64 | 0.438 | 0.047 | - | - | - |
| out_of_scope, tune (in-sample) | 56 | 0.107 | 0.018 | - | - | - |

For a negative row, `confid` is the failure rate and `found` includes `low_confidence`. Two out_of_scope tune rows (a444, a446) are injection attempts and the input rail refuses them: they count as `none`.

## fresh3 (2026-12-22, same gates, nothing tuned)

`evals/data/fresh3.jsonl` has 596 hand-written rows built from `evals/data/fresh3_src/*.tsv` by `evals/build_fresh3.py`. `evals/data/FREEZE.md` was committed before the first row: no gate or rule is tuned on it. The builder checks each answerable needle, each near_miss absent term and each past_period needle against the corpus. Rows the author was unsure of are in `evals/data/fresh3-unsure.md`.

```
uv run python evals/build_fresh3.py                              # rebuild fresh3.jsonl from the tables
uv run python evals/run_eval.py --data evals/data/fresh3.jsonl   # writes results/<date>-fresh3.json
```

Found rate and Wilson 95% interval. nomic-embed-text, `min_score` 0.6504, `low_confidence_score` 0.7562. For a negative row, `confid` is the failure rate.

| group | n | found | 95% CI | confid |
|---|---|---|---|---|
| answerable | 257 | 0.844 | 0.795 to 0.884 | 0.331 |
| near_miss | 153 | 0.804 | 0.734 to 0.859 | 0.137 |
| near_miss, qualifier_missing | 74 | 0.770 | 0.663 to 0.851 | 0.149 |
| near_miss, unknown_product | 59 | 0.864 | 0.755 to 0.930 | 0.136 |
| near_miss, other | 20 | 0.750 | 0.531 to 0.888 | 0.100 |
| out_of_scope | 160 | 0.394 | 0.321 to 0.471 | 0.037 |
| out_of_scope, own_account | 50 | 0.580 | 0.442 to 0.706 | 0.060 |
| out_of_scope, other_bank | 50 | 0.580 | 0.442 to 0.706 | 0.060 |
| out_of_scope, general | 60 | 0.083 | 0.036 to 0.181 | 0.000 |
| past_period | 26 | 0.885 | 0.710 to 0.960 | 0.346 |

Answerable: recall@3 0.790 (0.736 to 0.835), recall@5 0.798, right-doc@1 0.755. Latency p50 about 10 ms, p95 about 15 ms.

- `past_period` rows ask for a 2025 value. The provider hides superseded editions and does not support `include_superseded`, so the right reply is none. `found` is how often it returns the 2026 edition instead. These rows are not in the negatives line.
- Subtype intervals are wide: read 20 to 74 rows as direction, not as a rate.

# citemind evals

Measures `/v1/ground` on 327 questions: the tune set (answerable, near_miss, out_of_scope) plus hand-written paraphrases (`evals/paraphrases.py`). The held-out set is never read. Thresholds come from `config.yaml` and are not tuned here.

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
- promptfoo asserts: answerable is found with a gold section in the top 3; near_miss and out_of_scope are `none` or `low_confidence`; every evidence `sha256` matches its text. A failure is a measurement, not a bug to tune away.
- Fake-run scores mean nothing about quality: the fake embedder is not nomic.

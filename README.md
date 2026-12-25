# citemind

Local MeMo-style experiment and cite provider. A small model (the Memory) is LoRA-trained on the Markdown documents in `corpus.path`, then compared against retrieval over the same documents. Everything runs on a Mac through MLX and Ollama.

The provider serves `/v1/ground`. Retrieval always picks the span it returns, verbatim from the corpus. The Memory model never writes evidence: it is a decline signal, so a comparison with retrieval alone tests what the Memory adds (the decline decision), not a standalone memory answer.

## Quickstart

Requires Python 3.15, [uv](https://docs.astral.sh/uv/) and a running [Ollama](https://ollama.com).

```bash
uv sync
uv run pytest
```

Put the Markdown documents under `corpus.path` in `config.yaml`, then chunk them:

```bash
uv run citemind prep
```

Chunk sizes are estimated as words / 0.75, not counted with a real tokenizer.

## Run the demo

Pull the models once, then index the chunks and ask a question:

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
uv run citemind index
uv run citemind ask "What is the CHAPS fee?" --mode rag --trace
uv run citemind ui          # http://127.0.0.1:7860
```

`citemind index` rebuilds `data/corpus/index.npz` only when the chunks or the embedding model change. The page shows modes that are not built yet as unavailable, with the reason. Pick models with `citemind models` or in the page dropdowns.

## Train and serve the Memory

```bash
uv run citemind train                 # LoRA on data/qa/final.jsonl, writes runs/<run_id>/
uv run citemind serve --run <run_id>  # fuse, create memo-memory in Ollama, smoke test
uv run citemind ask "..." --mode memory
```

`citemind train` ends with a closed-book check on 100 training questions. A reply counts as recalled when it matches the stored answer exactly or with token F1 of at least 0.8. The gate is 80%, and the score goes to `runs/<run_id>/metrics.json`. `citemind serve` needs 18 of 20 Ollama replies to agree with MLX.

### GGUF step

Ollama 0.40 cannot import MLX-fused Qwen2 weights, so `citemind serve` loads a GGUF. After the first `citemind serve` fuses the adapter, convert `runs/<run_id>/fused` with llama.cpp's `convert_hf_to_gguf.py` (use a release matching your `llama-cli --version`, and its `gguf-py`). Save the result as `runs/<run_id>/memo-memory.gguf` and run `citemind serve` again.

```bash
python convert_hf_to_gguf.py runs/<run_id>/fused --outtype f16 --outfile runs/<run_id>/memo-memory.gguf
```

More steps (eval) will be added as each stage lands.

## Answerability gate (optional)

The provider can run a trained cross-encoder after the `min_score` check. It asks whether the top
two sections answer the question, and answers `none` with reason `below_gate` when they do not.
It is off unless `provider.answerability` is set. A `found` reply that passes is unchanged.

There is no committed measurement of the shipped model yet: run it (last bullet) and read the
result file. Expect it to turn away some answerable questions, so use it only where a `none` is
not final, such as a host with a fallback.

```bash
uv sync --extra answerability            # sentence-transformers and torch
# add a compute.md row first: the build runs a local 8B model, then trains
uv run citemind answerability build --generate --train
```

- The build writes questions from the corpus sections with `llama3.1:8b`, trains MiniLM-L12 with
  5 folds by document, and sets `min_logit` so 90 percent of dense-gated answerable questions pass.
  A fold's model trains on no pair whose question or span belongs to a held-out document. The
  build prints `gate_spans_held_out_pct`: the rest of the top spans are other documents' sections,
  which the fold's model did train on.
- It prints a `provider.answerability` block for `config.yaml`. Re-run it after any corpus change.
- It never reads `evals/` or `data/eval`. Paths under them are refused.
- The server loads the model at start and refuses to start if it is missing, was built for a
  different corpus gate (`min_score`, embedding model or base model), or if `min_logit` in the
  config is not the manifest's. It logs a warning when the served corpus differs from the build's.
- The shipped model trains on every document, but `min_logit` comes from fold models that never
  saw the question's document. On served traffic the final model is probably more confident on
  answerable and near-miss questions alike. That shift is not measured. No held-apart number exists
  for the shipped model.
- One scorer thread serves the gate, so requests are scored one at a time whatever
  `provider.limits.max_concurrency` says. Measure p50 and p95 with the real model (the `p50ms`
  and `p95ms` columns below, under load if needed) and give the host a `timeout_s` above them.
  A scorer busy for over 10 s is logged once and every request then gets a 503 until it returns.
- A restart that turns the gate on or changes `min_logit` changes answers under the same
  `index_version`. A host that caches by it may serve the old answers for its cache time.
- To measure it: `uv run python evals/run_eval.py --answerability` (writes
  `evals/results/<date>-answerability.json`; a plain run stays the dense-only baseline). Every
  row there is in-sample for the gate at document level, the paraphrase rows included. The run
  also counts eval rows that nearly repeat a question the build generated.

## Timing notes

- `deadline_ms` counts from the moment the server accepts the connection, so the TLS handshake and
  the body read are inside it. `timings_ms.total` counts from the parsed request, so it is never
  longer than the time the client measures.
- A burst from one consumer is never cut at accept: one peer may hold 3/4 of `max_connections`
  (24 of 32). Requests over `limits.max_concurrency` get `429 busy`. A flood above the cap is cut.
- The cap is applied at accept, before the TLS handshake. A peer that never authenticates can hold
  up to 24 sockets for up to 5 s each (`FIRST_READ_S`); before this change the limit was 16. The
  service listens on loopback with mutual TLS and a bearer token. The cap keeps one peer from
  using every socket and leaves a quarter for others. It does not stop a local process from
  tying up its 24 sockets, and it is not an authentication control.

## Layout

| Path | Purpose |
| --- | --- |
| `config.yaml` | Models, corpus and training settings |
| `models.yaml` | Memory base models that can be trained |
| `src/citemind/` | The `citemind` package and CLI |

# citemind

Local MeMo-style experiment. A small model (the Memory) is LoRA-trained on one public domain novel, then compared against RAG over the same text. Everything runs on a Mac through MLX and Ollama.

## Quickstart

Requires Python 3.15, [uv](https://docs.astral.sh/uv/) and a running [Ollama](https://ollama.com).

```bash
uv sync
uv run pytest
```

Get the novel ([Project Gutenberg #9185](https://www.gutenberg.org/ebooks/9185)) and chunk it:

```bash
mkdir -p data/raw
curl -L https://gutenberg.pglaf.org/cache/epub/9185/pg9185.txt -o data/raw/novel.txt
uv run citemind prep
```

Chunk sizes are estimated as words / 0.75, not counted with a real tokenizer.

## Run the demo

Pull the models once, then index the chunks and ask a question:

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
uv run citemind index
uv run citemind ask "Who is Thomas Larcher?" --mode rag --trace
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

Measured: it cuts near-miss questions answered `found` by half or more, at the cost of some
answerable ones. It still misses the near-miss target (found at most 0.25). Use it only where a
`none` is not final, such as a host with a fallback.

```bash
uv sync --extra answerability            # sentence-transformers and torch
# add a compute.md row first: the build runs a local 8B model, then trains
uv run citemind answerability build --generate --train
```

- The build writes questions from the corpus sections with `llama3.1:8b`, trains MiniLM-L12 with
  5 folds by document, and sets `min_logit` so 90 percent of dense-gated answerable questions pass.
- It prints a `provider.answerability` block for `config.yaml`. Re-run it after any corpus change.
- It never reads `evals/` or `data/eval`. Paths under them are refused.
- The server loads the model at start and refuses to start if it is missing or was built for a
  different corpus gate (`min_score`, embedding model or base model).
- To measure it: `uv run python evals/run_eval.py --answerability` (writes
  `evals/results/<date>-answerability.json`; a plain run stays the dense-only baseline).

## Layout

| Path | Purpose |
| --- | --- |
| `config.yaml` | Models, corpus and training settings |
| `models.yaml` | Memory base models that can be trained |
| `src/citemind/` | The `citemind` package and CLI |

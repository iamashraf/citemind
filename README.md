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

## Layout

| Path | Purpose |
| --- | --- |
| `config.yaml` | Models, corpus and training settings |
| `models.yaml` | Memory base models that can be trained |
| `src/citemind/` | The `citemind` package and CLI |

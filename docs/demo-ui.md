# Demo and chunking

Requires Python 3.14 or newer, [uv](https://docs.astral.sh/uv/) and a running [Ollama](https://ollama.com).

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

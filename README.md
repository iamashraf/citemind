# ask-MeMo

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
uv run memo prep
```

Chunk sizes are estimated as words / 0.75, not counted with a real tokenizer.

## Run the demo

Pull the models once, then index the chunks and ask a question:

```bash
ollama pull gpt-oss:20b
ollama pull nomic-embed-text
uv run memo index
uv run memo ask "Who is Thomas Larcher?" --mode rag --trace
uv run memo ui          # http://127.0.0.1:7860
```

`memo index` rebuilds `data/corpus/index.npz` only when the chunks or the embedding model change. The page shows modes that are not built yet as unavailable, with the reason. Pick models with `memo models` or in the page dropdowns.

More steps (prep, generate, train, serve, eval) will be added as each stage lands.

## Layout

| Path | Purpose |
| --- | --- |
| `config.yaml` | Models, corpus and training settings |
| `models.yaml` | Memory base models that can be trained |
| `src/memo/` | The `memo` package and CLI |

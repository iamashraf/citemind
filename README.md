# ask-MeMo

Local MeMo-style experiment. A small model (the Memory) is LoRA-trained on one public domain novel, then compared against RAG over the same text. Everything runs on a Mac through MLX and Ollama.

## Quickstart

Requires Python 3.15, [uv](https://docs.astral.sh/uv/) and a running [Ollama](https://ollama.com).

```bash
uv sync
uv run pytest
```

More steps (prep, generate, train, serve, eval) will be added as each stage lands.

## Layout

| Path | Purpose |
| --- | --- |
| `config.yaml` | Models, corpus and training settings |
| `models.yaml` | Memory base models that can be trained |
| `src/memo/` | The `memo` package and CLI |

# The Memory model

The Memory is a small model that is LoRA-trained on the documents in `corpus.path`. The provider does not need it. This page covers training and serving it, and the one provider mode that used it.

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

## The memory gate (experimental, not used live)

`provider.memory_gate` was a second gate: the trained Memory answers the question closed book, and a reply that starts with "Not stated in the documents." stops the retrieval answer (`none`, reason `below_gate`). Retrieval still picks the span. The code for it is on the local branch `scratch/memory-hybrid` and is not in `main`.

What was measured, with a 1.5B base (LoRA rank 64) trained on 1,191 pairs made from the bundle:

| Check | Result |
|---|---|
| Closed-book, 15 near-miss questions | 10 declined (base model: 0); 5 confident wrong values remain |
| Closed-book, 10 controls | 8 answered, 2 declined |
| Same-window A/B, 220 of 236 questions | 8 false answers of 104 (plain retrieval: 31); 47 correct of 116 (plain retrieval: 83) |
| Top retrieval score as a cut | No cut keeps 20 of the 23 removed false answers and returns 30 of the 48 extra declines |

The gate removed false answers and declined 48 more answerable questions. The pre-registered rule for correct answers failed, so the mode is stopped.

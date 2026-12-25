# citemind

[![Python](https://img.shields.io/badge/python-3.14%2B-blue)](pyproject.toml)
![Contract](https://img.shields.io/badge/contract-0.6-informational)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Tests: 1413 passed (`uv run pytest -q`), no GPU needed. A clean clone gives 3 skips: the tests that need `corpus/`.

citemind answers a question from a set of approved documents. It returns the matching document text word for word as evidence, or `none` when the documents do not cover the question. No language model sits in the answer path.

It is one of three interchangeable knowledge providers: citetrail, citesearch and citemind. An LLM app that speaks the same HTTP contract can use any of them.

## Why it exists

An LLM alone invents facts: ask it a bank's late payment fee and it can give a confident number that does not exist. With citemind the app gets text it can quote and check, or an explicit `none`. Retrieval alone answers in 12 ms at the median.

## How it works

```mermaid
flowchart LR
    host["Host app"] -->|"mutual TLS + bearer token"| srv["/v1/ground"]
    srv --> embed["Embed the question (nomic-embed-text)"]
    embed --> search["Search sections and sub-spans, hide documents the labels do not cover"]
    search --> score["Score gate: min_score"]
    score -->|"below"| none["status: none + reason"]
    score --> scope["Scope guard: other banks, unknown products, own account, actions, years"]
    scope -->|"refused"| none
    scope --> found["status: found + verbatim text"]
```


## Try it in 2 minutes

Needs [uv](https://docs.astral.sh/uv/), Python 3.14 or newer and [Ollama](https://ollama.com) with `nomic-embed-text`.

```bash
ollama pull nomic-embed-text
uv sync
mkdir -p data/provider corpus/docs
openssl rand -hex 16 > data/provider/token
cat > corpus/docs/late-fees.md <<'EOF'
---
audience: public
approved_by: product-governance
effective_date: 2026-01-01
---
# Late fees

## Credit card

The late payment fee on a credit card is £15. It is charged once per statement.
EOF
```

Set `corpus.path` to `corpus/docs` in `config.yaml`, start the provider (port 8443) and ask:

```bash
uv run citemind provider &
curl -s -H 'Content-Type: application/json' -H "Authorization: Bearer $(cat data/provider/token)" \
  http://127.0.0.1:8443/v1/ground \
  -d '{"query":"What is the late payment fee on a credit card?","labels":["public"],"deadline_ms":2000}'
```

The reply holds `"status": "found"` and the section text. Ask about the weather and it returns `"status": "none", "reason": "below_gate"`.

## Plug it into your app

Send `POST /v1/ground` with `query`, `labels` and `deadline_ms`. `max_items` (up to 5), `as_of`, `include_superseded` and `timings` are optional.

| Reply | Meaning |
|---|---|
| `found` | `evidence` lists spans: `text`, `sha256`, `document_id`, `heading_path`, `labels`, `effective_date`, `score`. `low_confidence` says the top score is under `low_confidence_score` |
| `none` | `reason` is `not_in_corpus`, `below_gate`, `deadline`, `refused`, `out_of_scope` or `item_too_long` |
| 429, 503 | Busy or overloaded. Retry after the `Retry-After` header |

`GET /v1/capabilities` returns the contract version (0.6), the limits and the `index_version`, a hash of the served spans. Hosts that cache answers can key on it.

For mutual TLS, set `provider.tls` and `provider.allowed_san` in `config.yaml`. The live setup listens on 127.0.0.1:8730.

To add or change documents without a restart, set `write_token_file` and `ingest_dir`, then use `PUT /v1/documents/{id}`. `citemind bundle-put` loads a whole citetrail bundle. See [ingest and bundle-put](docs/ingest-and-bundle.md).

## Measured results

The citelab suites ran on the same 34 documents and 236 questions (120 must be declined, 116 can be answered), plain retrieval.

| | citemind | citetrail /v1 | citesearch |
|---|---|---|---|
| False answers of 120 | 33 | 8 to 11 | 2 |
| Correct of 116 | 83 | 92 to 95 | 25 |
| p50 latency | 12 ms | about 2 s | 59 ms |

- Contract v0.3 to v0.6: 0 failures. On a scratch instance 69, 51, 1 and 4 cases pass and 6, 15, 12 and 6 skip. On the live target the cases that write documents skip, because it has no ingest identity.
- Live regressions: 11 of 11 pass.
- Of the 33 false answers, 27 are near-miss questions, such as a product the bank does not offer.

## Settings and modes

| Setting | Default | What it does |
|---|---|---|
| `provider.min_score` | 0.6835 | Spans scoring below it are dropped |
| `provider.low_confidence_score` | 0.785 | Under it, `found` carries `low_confidence: true` |
| `provider.scope` | on | Refuses or flags other banks, unknown products, own-account and action requests, years |
| `provider.embed_keep_alive` | unset | Unset keeps the embedding model loaded. Set a value with units, such as `30m`, to let it unload |
| `provider.answerability` | off | Optional cross-encoder second gate. See [the gate](docs/answerability-gate.md) |

The thresholds were measured for `nomic-embed-text` and the sub-span scheme. The server refuses to start with another embedding model.

Plain retrieval is the live mode. The trained Memory model and the memory-hybrid gate are experimental and are not in `main`. The hybrid failed its pre-registered A/B: its false answers matched citetrail's, but it answered 47 of 116 questions correctly against 92 to 95. See [the Memory model](docs/memory-training.md).

## Known limits

- It returns document text. It does not write an answer, so a host that wants prose must add a model.
- It gives false answers on near-miss questions: 27 of 120 in the run above.
- Thresholds are calibrated on one corpus and one embedding model. Re-run `citemind calibrate` after a corpus change.
- The store holds at most 1000 documents and 20,000 spans.
- `corpus/` and `data/` are not in the repository.

## For contributors

```bash
uv sync
uv run pytest -q
uv run ruff check src tests
```

| Path | Purpose |
|---|---|
| `config.yaml` | Provider, corpus, model and training settings |
| `models.yaml` | Base models the Memory can train on |
| `src/citemind/` | The package and the `citemind` CLI |
| `src/citemind/provider/` | The `/v1/ground` server, store and gates |
| `evals/` | Retrieval evals (`evals/README.md`) |
| `docs/` | [Demo and chunking](docs/demo-ui.md), [timing and limits](docs/timing-and-limits.md), [answerability gate](docs/answerability-gate.md), [Memory model](docs/memory-training.md), [ingest](docs/ingest-and-bundle.md) |

Do not commit `data/`, `corpus/`, keys, tokens, adapters or model weights.

## License

Apache-2.0, see [LICENSE](LICENSE).

# Ingest and bundle-put

Ingest is off unless `provider.write_token_file` is set. The write token must differ from the read token. With mutual TLS, `write_allowed_san` must not overlap `allowed_san`.

## Endpoints

| Call | Use |
|---|---|
| `PUT /v1/documents/{id}` | Add or replace a document |
| `GET /v1/documents` | List ids with the sha256 of each text |
| `DELETE /v1/documents/{id}` | Delete a document (it leaves a tombstone) |
| `POST /v1/documents/{id}/purge` | Remove the text for good (needs `purge_token_file`) |

A PUT body has `text`, `labels`, `effective_date` (YYYY-MM-DD, not in the future), `approved_by`, `source` and `content_sha256` of the text. The text uses LF line endings, has no front matter, and starts with `# Title` then a blank line. Ids match `[a-z0-9][a-z0-9-]{0,99}`. `index`, `log` and `readme` are reserved. The text must not contain the line `# Related`.

## Load a citetrail bundle

`citemind bundle-put` sends each document of a citetrail bundle through these endpoints:

```bash
uv run citemind bundle-put --bundle <bundle dir> --expect-hash <bundle sha256> \
  --port 8730 --ca ca.crt --cert ingest.crt --key ingest.key --token-file write-token \
  --out manifest.json
```

- It stops when the bundle hash differs from `--expect-hash`.
- The id is the file name without `.md`. Index files are skipped.
- Labels, effective date and approver come from the `x-synapse-labels`, `x-synapse-effective_date` and `x-synapse-approved_by` front matter keys.
- A document named `<id>-<year>` is superseded by `<id>` and stays readable as an old edition.
- The `# Related` link list at the end of each file is cut, because the API reserves that line. The manifest holds the sha256 of the full body and of the text sent.
- After the PUTs it lists the store and checks that every sha256 matches.

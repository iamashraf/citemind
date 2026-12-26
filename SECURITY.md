# Security

## Report a vulnerability

Do not open a public issue for a security problem.

Use GitHub private reporting: open the repository's **Security** tab and choose **Report a vulnerability**. If that button is missing, message the repository owner through their GitHub profile and ask for a private channel. Do not put details in the first message.

Include:

- What you found and where (file, endpoint, setting).
- Steps to reproduce it, or a request that triggers it.
- What an attacker gains.

You will get a reply from the owner. Please give them time to fix the problem before you share it.

## What counts

citemind is a knowledge provider. It serves approved documents over mutual TLS with bearer tokens. These are in scope:

- Reaching the `/v1/ground` or ingest API without the right client certificate or token.
- Reading a document whose labels the caller is not allowed to see.
- Writing, changing or deleting documents without the ingest identity.
- Leaking secrets, tokens or private documents through logs, errors or responses.
- A request that crashes or hangs the server.

Out of scope: problems in Ollama, Python or other software that citemind uses, and findings that need access to the host machine or its files.

## Supported versions

Only the latest commit on `main`.

## Keep secrets out of the repo

Tokens, keys, certificates, adapters and model weights stay out of git (see `.gitignore`). If you find one in the history, report it the same way.

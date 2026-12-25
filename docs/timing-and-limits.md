# Timing and limits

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

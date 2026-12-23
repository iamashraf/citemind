"""Contract v0.4 (rev 5) conformance cases for citemind, a synchronous provider that retains.

Covered here: E-01, E-03 to E-29, E-34 to E-36, E-38 to E-40, E-45, E-46, E-48 to E-54, E-62 to
E-66. The HTTP side (E-01 to E-03, E-36, E-39, E-45, capabilities, ground fields) is in
tests/provider/server/test_retain_http.py.

Not applicable to citemind, with the reason:
  E-02, E-41, E-67  supports.supersedes_mode is static ("retain" whenever ingest is on): there is
                    no tombstone mode and no operator switch. E5 and E17 hold in every mode.
  E-30, E-31, E-37  asynchronous providers only (supports.ingest_async is false here).
  E-32, E-33, E-42-E-44, E-56-E-61  host behaviour: a provider has nothing to run.
  E-47, E-55        S11 load shedding: IN SCOPE (capabilities.load is declared) but NOT BUILT.
                    citemind has no admission queue and answers 429 busy at its concurrency
                    limit, so these two cases fail by design. The static zeros in load also make
                    citemind look idle to any load-based routing.
"""

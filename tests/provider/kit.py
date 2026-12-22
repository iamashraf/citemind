"""Helpers the store tests share."""

import pytest

from citemind.provider.ingest_record import Rejected
from citemind.provider.server.retriever import SnapshotRetriever

ALL = frozenset({"public", "verified"})
FEE = "# Card fees\n\nThe late payment fee is £12.\n"
LOAN = "# Loan terms\n\nThe loan rate is fixed for five years.\n"


def found(store, embedder, query="late payment fee", labels=ALL) -> list[str]:
    ret = SnapshotRetriever(store.snapshot, embedder, "citemind")
    return [h.document_id for h in ret.search(query, labels, 5, 1.0)]


def rejected(call) -> tuple[int, str, str | None]:
    with pytest.raises(Rejected) as err:
        call()
    return err.value.status, err.value.error, err.value.field

"""The provider's unit of knowledge: one document, as the host approved it."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentRecord:
    id: str  # relative path without .md, so cards/fees and loans/fees differ
    text: str  # the body after any front matter, verbatim
    labels: frozenset[str]  # a caller must hold all of them; none means nobody may read it
    effective_date: str  # YYYY-MM-DD or ""
    superseded_by: str | None = None
    tags: tuple[str, ...] = ()
    revision: int = 1
    valid_until: str | None = None  # exclusive end of a retained edition (contract v0.4)

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

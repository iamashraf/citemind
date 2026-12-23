"""Split a document into heading sections: the units the provider retrieves and cites."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from datetime import date

from citemind.provider.records import DocumentRecord
from citemind.provider.subspans import sub_texts

_HEADING = re.compile(r"(#{1,3}) +(\S.*?) *#*$")
_FENCE = re.compile(r"```|~~~")
_ID_BAD = re.compile(r"[^A-Za-z0-9._:/-]")  # also "@" and "#": they separate the date and span
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
MAX_PATH_CHARS = 160  # leaves room for "@date#sN" inside the 200-char id body


@dataclass(frozen=True)
class Span:
    doc_id: str
    n: int
    title: str
    heading_path: tuple[str, ...]
    text: str  # verbatim from the file
    labels: frozenset[str]
    effective_date: str
    superseded_by: str | None
    valid_until: str | None = None

    @property
    def embed_text(self) -> str:
        heading = self.heading_path[-1] if self.heading_path else self.title
        return f"{self.title} > {heading}\n{self.text}"

    @property
    def sub_embed_texts(self) -> tuple[str, ...]:
        """One text per paragraph, list item and table row, headed like embed_text."""
        heading = self.heading_path[-1] if self.heading_path else self.title
        return tuple(f"{self.title} > {heading}\n{t}" for t in sub_texts(self.text))


def is_iso_date(value: str) -> bool:
    """What Synapse accepts as effective_date: date.fromisoformat on YYYY-MM-DD."""
    try:
        return bool(_DATE.fullmatch(value)) and bool(date.fromisoformat(value))
    except ValueError:
        return False


def in_view(
    effective_date: str,
    superseded_by: str | None,
    valid_until: str | None,
    include_superseded: bool = False,
    as_of: str | None = None,
) -> bool:
    """Is an edition part of what a request asks for? E9 to E11, dates are UTC YYYY-MM-DD."""
    if as_of:
        return (
            is_iso_date(effective_date)
            and effective_date <= as_of
            and (not superseded_by or bool(valid_until) and as_of < valid_until)
        )
    return include_superseded or not superseded_by


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def evidence_sha256(text: str) -> str:
    return hashlib.sha256(normalise(text).encode()).hexdigest()


def evidence_id(span: Span, name: str) -> str:
    """<name>:<doc id>@<date>#s<n>. Cleaned and hashed as in citetrail: two paths never collide."""
    path = span.doc_id
    clean = _ID_BAD.sub("_", path)
    if clean != path or len(clean) > MAX_PATH_CHARS:
        clean = f"{clean[: MAX_PATH_CHARS - 9]}-{hashlib.sha256(path.encode()).hexdigest()[:8]}"
    date = f"@{span.effective_date}" if _DATE.fullmatch(span.effective_date) else ""
    return f"{name}:{clean}{date}#s{span.n}"


def split_spans(record: DocumentRecord) -> list[Span]:
    """One span per heading section; text before the first heading is its own span."""
    sections: list[tuple[tuple[str, ...], list[str]]] = []  # (heading path, lines)
    path: list[str] = []
    fenced = False
    for line in record.text.splitlines(keepends=True):
        if _FENCE.match(line.lstrip()):
            fenced = not fenced
        found = None if fenced else _HEADING.fullmatch(line.rstrip("\r\n"))
        if found:
            level = len(found[1])
            path = [*path[: level - 1], found[2]]
            sections.append((tuple(path), []))
        elif not sections:
            sections.append(((), []))
        sections[-1][1].append(line)
    title = next((p[0] for p, _ in sections if p), record.id)
    spans = []
    for heading_path, body in sections:
        if heading_path and not "".join(body[1:]).strip():  # a heading with nothing under it
            continue
        if text := "".join(body).rstrip():
            spans.append(
                Span(
                    record.id,
                    len(spans),
                    title,
                    heading_path,
                    text,
                    record.labels,
                    record.effective_date,
                    record.superseded_by,
                    record.valid_until,
                )
            )
    return spans

"""The only Synapse-specific code: Synapse front matter to a DocumentRecord."""

import re

import yaml

from citemind.provider.records import DocumentRecord

_FRONT = re.compile(r"---\n(.*?\n)---\n", re.S)


def parse_document(doc_id: str, raw: str) -> DocumentRecord | None:
    """None for a file without readable front matter (a README describes the folder)."""
    match = _FRONT.match(raw)
    if not match:
        return None
    try:
        meta = yaml.safe_load(match[1])
    except yaml.YAMLError, ValueError:  # ValueError: YAML builds 2026-02-30 as a date and fails
        return None
    if not isinstance(meta, dict):
        return None
    return DocumentRecord(
        id=doc_id,
        text=raw[match.end() :],
        labels=_labels(meta),
        effective_date=str(meta.get("effective_date") or ""),
        superseded_by=str(meta["superseded_by"]) if meta.get("superseded_by") else None,
        tags=tuple(re.findall(r"[^,\s]+", str(meta.get("tags") or ""))),
    )


def _labels(meta: dict) -> frozenset[str]:
    """Audience plus extra labels, as citetrail's concept_labels; scope adds agent:<id>."""
    extra = meta.get("labels")
    found = [meta.get("audience"), *(extra if isinstance(extra, list) else [])]
    scope = meta.get("scope")
    if isinstance(scope, str) and scope:
        found.append(f"agent:{scope.removeprefix('agent:')}")
    return frozenset(label for label in found if isinstance(label, str) and label)

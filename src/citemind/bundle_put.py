"""citetrail's bundle as ingest PUT bodies, outside the reader: same documents, derived metadata.

The bundle front matter carries x-synapse-effective_date, x-synapse-labels and
x-synapse-approved_by, which citemind's file reader does not read. Rules (all deterministic):
- one document per bundle .md that has front matter (index files have none and are skipped);
- id = the file stem; two files with one stem are an error;
- text = the body after the front matter, byte for byte, except that a "# Related" link footer
  (the page's list of links to other documents, no facts) is cut, because the PUT API reserves it;
- labels, effective_date, approved_by from the x-synapse- keys; tags from tags;
  source = "bundle:<relative path>";
- an edition "<id>-<year>" next to "<id>" is superseded by it (keep_superseded: still readable).
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import yaml

RESERVED = ("index", "log", "readme")  # the ids a PUT may not use
RELATED = "\n# Related\n\n"
Send = Callable[..., tuple[int, dict]]


def _split(text: str) -> tuple[dict, str]:
    end = text.find("\n---\n", 4)
    if not text.startswith("---\n") or end < 0:
        raise ValueError("no front matter")
    return yaml.safe_load(text[4:end]), text[end + 5 :]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def documents(bundle: Path) -> list[dict]:
    """PUT bodies, old editions first, each with body_sha256 and related_cut for the manifest."""
    out: dict[str, dict] = {}
    for path in sorted(bundle.rglob("*.md")):
        rel = path.relative_to(bundle)
        if any(p.startswith(".") for p in rel.parts):
            continue
        raw = path.read_bytes().decode()
        if path.stem in RESERVED or not raw.startswith("---\n"):
            continue  # an index file: links to documents, no facts
        meta, body = _split(raw)
        for key in ("x-synapse-effective_date", "x-synapse-labels", "x-synapse-approved_by"):
            if not meta.get(key):
                raise ValueError(f"{rel}: front matter has no {key}")
        cut = (
            body.split(RELATED, 1)[0] if RELATED in body else body
        )  # ends at the text's own newline
        doc_id = path.stem
        if doc_id in out:
            raise ValueError(f"id {doc_id} is used twice ({rel})")
        out[doc_id] = {
            "id": doc_id, "revision": 1, "text": cut, "labels": list(meta["x-synapse-labels"]),
            "effective_date": str(meta["x-synapse-effective_date"]),
            "approved_by": meta["x-synapse-approved_by"], "tags": list(meta.get("tags") or []),
            "source": f"bundle:{rel.as_posix()}", "content_sha256": _sha(cut),
            "body_sha256": _sha(body), "related_cut": cut != body,
        }  # fmt: skip
    for doc_id in list(out):
        stem, _, year = doc_id.rpartition("-")
        if year.isdigit() and len(year) == 4 and stem in out:
            out[stem]["supersedes"] = [*out[stem].get("supersedes", []), doc_id]
            out[stem]["keep_superseded"] = True
    return sorted(out.values(), key=lambda d: ("supersedes" in d, d["id"]))


def manifest(bundle: Path, snapshot: str) -> dict:
    """What was sent for each document, so the cut and the hashes can be audited."""
    rows = [
        {k: d[k] for k in ("id", "source", "body_sha256", "related_cut")}
        | {"sent_sha256": d["content_sha256"], "effective_date": d["effective_date"]}
        for d in documents(bundle)
    ]
    return {"snapshot_hash": snapshot, "documents": rows}


def put_all(send: Send, docs: list[dict]) -> None:
    """PUT each document, then check the store lists the same content_sha256 for every id."""
    for doc in docs:
        body = {k: v for k, v in doc.items() if k not in ("body_sha256", "related_cut")}
        status, reply = send("PUT", f"/v1/documents/{doc['id']}", body)
        if status not in (200, 201) or reply.get("content_sha256") != doc["content_sha256"]:
            raise ValueError(f"{doc['id']}: PUT gave {status}, sha256 differs from what was sent")
    _, listing = send("GET", "/v1/documents")
    served = {d["id"]: d.get("content_sha256") for d in listing.get("documents", [])}
    for doc in docs:
        if served.get(doc["id"]) != doc["content_sha256"]:
            raise ValueError(f"{doc['id']}: the store lists another sha256")

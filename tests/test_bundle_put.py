import hashlib
import json

import pytest

from citemind import bundle_put
from citemind.heldout import snapshot_hash

FM = (
    "---\ntype: Fee\ntitle: T\ntags:\n- cards\n- fees\nx-synapse-approved_by: governance\n"
    "x-synapse-effective_date: '{date}'\nx-synapse-labels:\n- {label}\n---\n"
)


def make(tmp_path):
    root = tmp_path / "bundle"
    (root / "fees").mkdir(parents=True)
    (root / "fees" / "cards-2025.md").write_text(
        FM.format(date="2025-01-01", label="public") + "# Cards 2025\n\nThe fee is 5 pounds.\n"
    )
    (root / "fees" / "cards.md").write_text(
        FM.format(date="2026-01-01", label="verified")
        + "# Cards\n\nThe fee is 6 pounds.\n\n# Related\n\n* [Old](/fees/cards-2025.md)\n"
    )
    (root / "fees" / "index.md").write_text("# Fees\n\n- [Cards](cards.md)\n")
    (root / "index.md").write_text("---\ntitle: Home\n---\n# Home\n\n- [Fees](fees/index.md)\n")
    return root


def test_documents_map_front_matter_and_cut_only_the_related_footer(tmp_path):
    docs = {d["id"]: d for d in bundle_put.documents(make(tmp_path))}
    assert sorted(docs) == ["cards", "cards-2025"]  # the index is skipped
    new, old = docs["cards"], docs["cards-2025"]
    assert (new["effective_date"], new["labels"], new["approved_by"]) == (
        "2026-01-01", ["verified"], "governance",
    )  # fmt: skip
    assert new["tags"] == ["cards", "fees"] and new["source"] == "bundle:fees/cards.md"
    assert new["text"] == "# Cards\n\nThe fee is 6 pounds.\n"  # footer cut, nothing else changed
    assert new["supersedes"] == ["cards-2025"] and new["keep_superseded"] is True
    assert old["text"] == "# Cards 2025\n\nThe fee is 5 pounds.\n" and "supersedes" not in old
    for d in docs.values():
        assert d["content_sha256"] == hashlib.sha256(d["text"].encode()).hexdigest()


def test_the_manifest_names_both_hashes_and_the_cut(tmp_path):
    root = make(tmp_path)
    m = bundle_put.manifest(root, snapshot_hash(root))
    assert m["snapshot_hash"] == snapshot_hash(root)
    row = {r["id"]: r for r in m["documents"]}["cards"]
    assert row["body_sha256"] != row["sent_sha256"] and row["related_cut"] is True
    assert {r["id"]: r for r in m["documents"]}["cards-2025"]["related_cut"] is False


def test_a_missing_field_or_a_clash_of_ids_is_refused(tmp_path):
    root = make(tmp_path)
    (root / "fees" / "cards.md").write_text("---\ntitle: T\n---\n# Cards\n\nbody\n")
    with pytest.raises(ValueError, match="x-synapse-effective_date"):
        bundle_put.documents(root)
    root = make(tmp_path / "two")
    (root / "other").mkdir()
    (root / "other" / "cards.md").write_text(
        FM.format(date="2026-01-01", label="public") + "# C\n\nbody\n"
    )
    with pytest.raises(ValueError, match="twice"):
        bundle_put.documents(root)


def test_put_all_sends_old_editions_first_and_checks_the_served_hash(tmp_path):
    root = make(tmp_path)
    served, order = {}, []

    def send(method, path, body=None):
        if method == "PUT":
            order.append(path)
            served[path.rsplit("/", 1)[1]] = body["content_sha256"]
            return 201, {"content_sha256": body["content_sha256"]}
        return 200, {"documents": [{"id": k, "content_sha256": v} for k, v in served.items()]}

    bundle_put.put_all(send, bundle_put.documents(root))
    assert order == ["/v1/documents/cards-2025", "/v1/documents/cards"]
    broken = lambda m, p, b=None: (201, {"content_sha256": "0" * 64})  # noqa: E731
    with pytest.raises(ValueError, match="sha256"):
        bundle_put.put_all(broken, bundle_put.documents(root))
    json.dumps(bundle_put.manifest(root, snapshot_hash(root)))

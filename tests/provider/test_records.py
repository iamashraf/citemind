import hashlib

from citemind.provider.records import DocumentRecord


def test_content_sha256_is_over_utf8_text():
    r = DocumentRecord("a/b", "héllo", frozenset({"public"}), "2026-01-01")
    assert r.content_sha256 == hashlib.sha256("héllo".encode()).hexdigest()

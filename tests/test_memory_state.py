import json

from citemind.memory_state import corpus_hash, memory_is_stale


def _run(tmp_path, corpus, hashed=True):
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    metrics = {"corpus_hash": corpus_hash(corpus)} if hashed else {}
    (run / "metrics.json").write_text(json.dumps(metrics))
    return run


def test_fresh_then_stale_after_edit_or_add(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("one")
    run = _run(tmp_path, corpus)
    assert not memory_is_stale(run, corpus)
    (corpus / "a.md").write_text("two")
    assert memory_is_stale(run, corpus)
    run = _run(tmp_path, corpus)
    (corpus / "b.md").write_text("new")
    assert memory_is_stale(run, corpus)


def test_only_markdown_files_count(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    (corpus / "a.md").write_text("one")
    before = corpus_hash(corpus)
    (corpus / "notes.txt").write_text("x")
    (corpus / ".DS_Store").write_bytes(b"x")
    (corpus / "sub" / "img.png").write_bytes(b"x")
    assert corpus_hash(corpus) == before
    (corpus / "sub" / "b.md").write_text("two")
    assert corpus_hash(corpus) != before


def test_missing_hash_or_metrics_is_stale(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    assert memory_is_stale(_run(tmp_path, corpus, hashed=False), corpus)
    assert memory_is_stale(tmp_path / "nope", corpus)

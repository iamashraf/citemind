from pathlib import Path

from citemind.config import load_config


def test_repo_config_loads():
    cfg = load_config(Path(__file__).parent.parent / "config.yaml")
    assert cfg.corpus.chunk_tokens == 1000
    assert cfg.executive.max_follow_ups == 8
    assert cfg.rag.embedding_model == "nomic-embed-text"

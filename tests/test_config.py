from pathlib import Path

import pytest

from citemind.config import SCOPE_ACTIONS, _provider, load_config


def test_repo_config_loads():
    cfg = load_config(Path(__file__).parent.parent / "config.yaml")
    assert cfg.corpus.chunk_tokens == 1000
    assert cfg.executive.max_follow_ups == 8
    assert cfg.rag.embedding_model == "nomic-embed-text"


# the provider block of the live server config (data/provider/live/cfg.yaml): no scope block
LIVE_PROVIDER = {
    "name": "citemind",
    "host": "127.0.0.1",
    "port": 8730,
    "allowed_san": ["spiffe://synapse.internal/knowledge"],
    "min_score": 0.6835,
    "low_confidence_score": 0.785,
    "calibrated_model": "nomic-embed-text",
    "calibrated_scheme": "subspans-max-v1",
    "embed_keep_alive": "30m",
    "vector_cache_dir": "/x/cache",
    "ingest_labels": ["public", "verified"],
    "limits": {"max_query_chars": 300, "max_items": 5, "max_item_chars": 50000},
    "write_allowed_san": ["spiffe://synapse.internal/knowledge-ingest"],
    "ingest_dir": "/x/store",
    "tls": {"cert": "/x/tls.crt", "key": "/x/tls.key", "client_ca": "/x/ca.crt"},
    "token_file": "/x/token",
}


def test_a_config_without_a_scope_block_gets_the_guard_on_with_default_actions():
    p = _provider(LIVE_PROVIDER)
    assert p.scope.enabled is True
    assert p.scope.actions == SCOPE_ACTIONS
    assert (p.min_score, p.low_confidence_score) == (0.6835, 0.785)
    p.check_model("nomic-embed-text")  # start validation still holds


def test_a_scope_block_overrides_one_rule_and_can_switch_the_guard_off():
    p = _provider({**LIVE_PROVIDER, "scope": {"actions": {"year": "refuse"}}})
    assert p.scope.actions == SCOPE_ACTIONS | {"year": "refuse"}
    assert _provider({**LIVE_PROVIDER, "scope": {"enabled": False}}).scope.enabled is False


def test_the_old_per_rule_switches_fail_at_load_with_the_new_names():
    with pytest.raises(ValueError, match=r"provider\.scope: banks.*provider\.scope\.actions"):
        _provider({**LIVE_PROVIDER, "scope": {"enabled": True, "banks": False}})

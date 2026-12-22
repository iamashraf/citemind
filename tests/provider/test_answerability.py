"""The serve side of the gate: text format, ScorerGate, load_gate, the lazy CrossEncoderScorer."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from kit import FakeScorer
from server.conftest import hit
from typer.testing import CliRunner

from citemind.cli import app
from citemind.config import Answerability, load_config
from citemind.provider.answerability import (
    BASE_MODEL,
    MANIFEST,
    CrossEncoderScorer,
    ScorerGate,
    load_gate,
    pair_text,
)
from citemind.provider.server import ground as ground_mod
from citemind.provider.server.contract import GroundRequest
from citemind.provider.server.ground import DeadlineExceeded

REPO_CONFIG = load_config(Path(__file__).parents[2] / "config.yaml")


def test_pair_text_is_title_last_heading_then_the_first_1800_chars():
    assert pair_text("Cards", "Cards > Fees > Late", "x" * 2000) == "Cards > Late\n" + "x" * 1800
    assert pair_text("Cards", "", "body") == "Cards > Cards\nbody"


def test_a_negative_or_zero_timeout_is_a_deadline_without_waiting():
    gate = ScorerGate(FakeScorer(delay=0.3), 0.0)
    with pytest.raises(DeadlineExceeded):
        gate.passes("q", [hit(1)], -1.0)


def test_scoring_after_the_deadline_is_none_even_if_the_scorer_finished():
    now = [0.0]

    class Late:
        def passes(self, question, hits, timeout):
            now[0] = 5.0  # the scorer returned, but the host's time is spent
            return True

    request = GroundRequest("late fee", frozenset({"public", "verified"}), 1000, 5)
    ret = type("R", (), {"index_version": "v", "search": lambda *a: [hit(1, 0.9)]})()
    cfg = replace(REPO_CONFIG.provider, name="citemind")
    reply = ground_mod.ground(ret, request, cfg, 1.0, clock=lambda: now[0], gate=Late())
    assert reply["status"] == "none" and reply["reason"] == "deadline"


def build_dir(tmp_path, **manifest):
    (tmp_path / MANIFEST).write_text(json.dumps({
        "base": BASE_MODEL, "min_score": REPO_CONFIG.provider.min_score,
        "embedding_model": REPO_CONFIG.provider.calibrated_model, **manifest,
    }))  # fmt: skip
    return Answerability(str(tmp_path), -2.4, BASE_MODEL)


def provider(tmp_path, **manifest):
    return replace(REPO_CONFIG.provider, answerability=build_dir(tmp_path, **manifest))


def test_no_config_means_no_gate():
    assert load_gate(replace(REPO_CONFIG.provider, answerability=None)) is None


def test_a_configured_gate_loads_with_the_threshold_from_config(tmp_path):
    gate = load_gate(provider(tmp_path), FakeScorer())
    assert isinstance(gate, ScorerGate) and gate.min_logit == -2.4


@pytest.mark.parametrize("key", ["base", "min_score", "embedding_model"])
def test_a_model_built_for_something_else_is_refused(tmp_path, key):
    with pytest.raises(ValueError, match=f"another {key}"):
        load_gate(provider(tmp_path, **{key: "other"}), FakeScorer())


def test_a_model_dir_without_a_manifest_is_refused(tmp_path):
    cfg = replace(REPO_CONFIG.provider, answerability=Answerability(str(tmp_path), 0.0, BASE_MODEL))
    with pytest.raises(ValueError, match="build it first"):
        load_gate(cfg, FakeScorer())


def test_a_missing_model_dir_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="not a folder"):
        CrossEncoderScorer(tmp_path / "nope").load()


def test_without_sentence_transformers_the_error_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import raises ImportError
    with pytest.raises(ValueError, match="uv sync --extra answerability"):
        CrossEncoderScorer(tmp_path).load()


def test_the_scorer_is_not_loaded_until_used(tmp_path):
    scorer = CrossEncoderScorer(tmp_path / "nope")  # no error, no import
    assert scorer._model is None


def write_config(tmp_path, answerability):
    raw = yaml.safe_load((Path(__file__).parents[2] / "config.yaml").read_text())
    (tmp_path / "token").write_text("t")
    raw["corpus"]["path"] = str(tmp_path)
    raw["provider"] |= {"port": 0, "token_file": str(tmp_path / "token"), "vector_cache_dir": None}
    raw["provider"]["answerability"] = answerability
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_the_config_block_loads_and_absent_means_off(tmp_path):
    block = {"model_dir": "m", "min_logit": -2.4, "calibrated_base": BASE_MODEL}
    assert load_config(write_config(tmp_path, block)).provider.answerability == Answerability(
        "m", -2.4, BASE_MODEL
    )
    assert load_config(write_config(tmp_path, None)).provider.answerability is None
    assert REPO_CONFIG.provider.answerability is None  # off until someone builds and pastes it


def test_the_server_refuses_to_start_when_the_model_dir_is_missing(tmp_path, monkeypatch, embedder):
    monkeypatch.setattr("citemind.cli_provider.OllamaClient", lambda *a, **k: embedder)
    block = {"model_dir": str(tmp_path / "gone"), "min_logit": -2.4, "calibrated_base": BASE_MODEL}
    result = CliRunner().invoke(app, ["provider", "--config", str(write_config(tmp_path, block))])
    assert result.exit_code == 1 and "Cannot start the provider" in result.output

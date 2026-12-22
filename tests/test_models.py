import shutil
from pathlib import Path

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from citemind import models
from citemind.cli import app

ROOT = Path(__file__).parent.parent
TAGS = {"models": [{"name": "qwen3:30b-a3b"}, {"name": "gpt-oss:20b"}]}


def tags_transport():
    return httpx.MockTransport(lambda req: httpx.Response(200, json=TAGS))


def test_list_ollama_models_sorted():
    assert models.list_ollama_models(transport=tags_transport()) == ["gpt-oss:20b", "qwen3:30b-a3b"]


def test_load_memory_bases():
    bases = models.load_memory_bases()
    assert [b.hf_id for b in bases] == ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
    assert {b.license for b in bases} == {"apache-2.0"}


def test_save_picks_updates_only_named_keys(tmp_path):
    cfg = tmp_path / "config.yaml"
    shutil.copy(ROOT / "config.yaml", cfg)
    models.save_picks({"judge": "qwen3:30b-a3b", "embedding": "other-embed"}, cfg)
    raw = yaml.safe_load(cfg.read_text())
    assert raw["eval"]["judge_model"] == "qwen3:30b-a3b"
    assert raw["rag"]["embedding_model"] == "other-embed"
    assert raw["generator"]["model"] == "qwen3:30b-a3b"
    assert raw["executive"]["model"] == "gpt-oss:20b"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    for name in ("config.yaml", "models.yaml"):
        shutil.copy(ROOT / name, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(models, "list_ollama_models", lambda: ["gpt-oss:20b", "qwen3:30b-a3b"])
    return tmp_path


def test_cli_saves_pick(workdir):
    result = CliRunner().invoke(app, ["models", "--judge", "qwen3:30b-a3b"])
    assert result.exit_code == 0
    assert yaml.safe_load((workdir / "config.yaml").read_text())["eval"]["judge_model"] == (
        "qwen3:30b-a3b"
    )
    assert "Qwen/Qwen2.5-7B-Instruct" in result.output


def test_cli_rejects_uninstalled_model(workdir):
    before = (workdir / "config.yaml").read_text()
    result = CliRunner().invoke(app, ["models", "--executive", "nope:1b"])
    assert result.exit_code != 0
    assert (workdir / "config.yaml").read_text() == before

"""Discover installed Ollama models and persist model picks in config.yaml."""

from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

from citemind.config import DEFAULT_PATH

MODELS_PATH = Path("models.yaml")
# CLI pick name -> config.yaml location
PICKS = {
    "generator": ("generator", "model"),
    "executive": ("executive", "model"),
    "judge": ("eval", "judge_model"),
    "embedding": ("rag", "embedding_model"),
}


@dataclass
class MemoryBase:
    ollama_name: str
    hf_id: str
    license: str


def list_ollama_models(
    base_url: str = "http://localhost:11434", transport: httpx.BaseTransport | None = None
) -> list[str]:
    with httpx.Client(base_url=base_url, transport=transport) as http:
        resp = http.get("/api/tags")
        resp.raise_for_status()
    return sorted(m["name"] for m in resp.json()["models"])


def load_memory_bases(path: Path = MODELS_PATH) -> list[MemoryBase]:
    return [MemoryBase(**entry) for entry in yaml.safe_load(path.read_text())]


def save_picks(picks: dict[str, str], path: Path = DEFAULT_PATH) -> None:
    raw = yaml.safe_load(path.read_text())
    for name, model in picks.items():
        section, key = PICKS[name]
        raw[section][key] = model
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

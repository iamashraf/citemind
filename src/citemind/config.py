"""Typed access to config.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path("config.yaml")


@dataclass
class Corpus:
    path: str
    chunk_tokens: int
    overlap_tokens: int


@dataclass
class Backend:
    backend: str
    model: str


@dataclass
class Memory:
    base_model: str
    system_prompt: str
    ollama_name: str


@dataclass
class Train:
    lora_rank: int
    learning_rate: float
    epochs: int
    batch_size: int
    max_seq_length: int
    fine_tune_type: str = "lora"  # "lora" or "full" (the paper trains the whole model)


@dataclass
class Executive(Backend):
    max_sub_questions: int
    max_follow_ups: int


@dataclass
class Eval:
    judge_backend: str
    judge_model: str


@dataclass
class Rag:
    embedding_model: str
    top_k: int


@dataclass
class Ui:
    host: str
    port: int


@dataclass
class Config:
    corpus: Corpus
    generator: Backend
    memory: Memory
    train: Train
    executive: Executive
    eval: Eval
    rag: Rag
    ui: Ui


def load_config(path: Path = DEFAULT_PATH) -> Config:
    raw = yaml.safe_load(path.read_text())
    return Config(
        corpus=Corpus(**raw["corpus"]),
        generator=Backend(**raw["generator"]),
        memory=Memory(**raw["memory"]),
        train=Train(**raw["train"]),
        executive=Executive(**raw["executive"]),
        eval=Eval(**raw["eval"]),
        rag=Rag(**raw["rag"]),
        ui=Ui(**raw["ui"]),
    )

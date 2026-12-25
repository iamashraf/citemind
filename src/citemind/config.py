"""Typed access to config.yaml."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from citemind.provider.subspans import SCHEME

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
class Limits:
    max_query_chars: int = 300  # Synapse sends at most 300
    max_items: int = 5
    max_item_chars: int = 50_000  # Synapse refuses longer evidence
    max_deadline_ms: int = 2300  # Synapse's total budget
    max_body_bytes: int = 16 * 1024
    max_concurrency: int = 2
    max_connections: int = 32  # open sockets, TLS handshake and slow clients included
    max_document_bytes: int = 262_144  # ingest only: the largest text a PUT may carry
    max_documents: int = 1000  # ingest only
    max_total_spans: int = 20_000  # whole store, ~60 MB of vectors; a PUT or seed over it fails
    max_total_vectors: int = 80_000  # sections plus sub-spans, 4 per span; a PUT or seed over fails


@dataclass
class Tls:
    cert: str
    key: str
    client_ca: str


@dataclass
class Answerability:
    model_dir: str  # a cross-encoder written by `citemind answerability build`
    min_logit: float  # raw logit: the best of the top two spans must reach it
    calibrated_base: str  # the base model the build trained from; the build manifest must agree

    def __post_init__(self):
        ok = isinstance(self.min_logit, int | float) and not isinstance(self.min_logit, bool)
        if not ok or not math.isfinite(self.min_logit):  # a string, NaN or inf would never gate
            raise ValueError("provider.answerability.min_logit must be a finite number")
        self.min_logit = float(self.min_logit)


# The typed scope guard's rules and default actions. A rule's name is also its note, its log token
# and its key in capabilities.scope_hits. refuse: none; flag: found, the note, low_confidence true.
SCOPE_ACTIONS = {
    "other_bank": "refuse",
    "unknown_product": "refuse",
    "own_account": "flag",
    "action_request": "refuse",
    "qualifier_unattested": "flag",
    "year": "flag",
}


@dataclass
class Scope:
    """The typed scope guard (provider/scope.py): on by default; a rule refuses, flags or is off."""

    enabled: bool = True
    actions: dict[str, str] = field(default_factory=dict)  # merged over SCOPE_ACTIONS

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("provider.scope.enabled must be true or false")
        given = self.actions if self.actions is not None else {}
        if (
            not isinstance(given, dict)
            or not set(given) <= set(SCOPE_ACTIONS)
            or not set(given.values()) <= {"refuse", "flag", "off"}
        ):
            rules = ", ".join(SCOPE_ACTIONS)
            raise ValueError(f"provider.scope.actions: rules {rules}; actions refuse, flag, off")
        self.actions = SCOPE_ACTIONS | given


@dataclass
class Provider:
    name: str  # also the evidence id namespace
    host: str
    port: int
    token_file: str
    allowed_san: list[str]  # client identities (URI SAN); needed when tls is set
    min_score: float | None  # unset on purpose: measure it, the server refuses to start without
    low_confidence_score: float | None = None
    tls: Tls | None = None
    limits: Limits = field(default_factory=Limits)
    write_token_file: str | None = None  # unset: ingest is off and /v1/documents is 404
    write_allowed_san: list[str] = field(default_factory=list)  # needed with tls and ingest
    purge_token_file: str | None = None  # unset: purge is not declared; needs write_token_file
    ingest_dir: str | None = None  # the document store; seeded from corpus.path once
    ingest_labels: list[str] | None = None  # allowlist for PUT labels; unset: any label
    calibrated_model: str | None = None  # the embedding model min_score was measured with
    calibrated_scheme: str | None = None  # what is embedded (sub-spans or not) when it was measured
    embed_keep_alive: str | None = None  # unset: pinned (-1). With units: a bare number is seconds
    vector_cache_dir: str | None = None  # read-only mode only: the ingest store keeps its own cache
    answerability: Answerability | None = None  # unset: no second gate
    scope: Scope = field(default_factory=Scope)

    def check_model(self, embedding_model: str | None) -> None:
        # shortcut: None skips the check for library callers; the CLI always passes the model
        if embedding_model is None:
            return
        if self.calibrated_model != embedding_model:
            raise ValueError("provider.calibrated_model differs from rag.embedding_model")
        if self.calibrated_scheme != SCHEME:
            raise ValueError(f"provider.calibrated_scheme must be {SCHEME}: run citemind calibrate")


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
    provider: Provider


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
        provider=_provider(raw["provider"]),
    )


def _provider(raw: dict) -> Provider:
    raw = dict(raw)
    tls = raw.pop("tls", None)
    limits = raw.pop("limits", None) or {}
    gate = raw.pop("answerability", None)
    scope = raw.pop("scope", None) or {}
    if old := {"banks", "own_account", "catalogue", "qualifiers"} & set(scope):
        raise ValueError(
            f"provider.scope: {', '.join(sorted(old))} are replaced by provider.scope.actions "
            f"({', '.join(SCOPE_ACTIONS)}: refuse|flag|off)"
        )
    return Provider(
        **raw,
        tls=Tls(**tls) if tls else None,
        limits=Limits(**limits),
        answerability=Answerability(**gate) if gate else None,
        scope=Scope(**scope),
    )

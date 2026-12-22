"""The optional answerability gate: a trained cross-encoder that asks "does this span answer it?".

Dense similarity cannot tell a question a span covers from one it only shares words with. The gate
scores (question, span) pairs and passes a request when the best of the top two spans reaches
min_logit. Everything the build measured depends on the exact text, length and RAW logits used
here, so the build imports pair_text and the constants from this module.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Protocol

from citemind.config import Provider
from citemind.provider.server.ground import GATE_SPANS, DeadlineExceeded, Hit

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
MAX_LENGTH = 384  # tokens per pair
TEXT_CHARS = 1800  # of a span, before tokenising
MANIFEST = "manifest.json"


class Scorer(Protocol):
    def score(self, question: str, texts: list[str]) -> list[float]:
        """One raw logit per text, in order. Raises on any failure."""
        ...


def pair_text(title: str, heading_path: str, text: str) -> str:
    """The span as the model saw it in training: title, last heading, then the body."""
    heading = heading_path.split(" > ")[-1] if heading_path else title
    return f"{title} > {heading}\n{text[:TEXT_CHARS]}"


class CrossEncoderScorer:
    """sentence-transformers CrossEncoder, imported and loaded on first use (or by load())."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._model = None
        self._identity = None

    def load(self) -> None:
        """Loads now so a bad model_dir stops the server at start. Raises ValueError."""
        if self._model is not None:
            return
        if not self.model_dir.is_dir():
            raise ValueError(f"provider.answerability.model_dir {self.model_dir} is not a folder")
        try:
            import torch  # optional dependency: only imported when the gate is on
            from sentence_transformers import CrossEncoder
        except ImportError as err:
            raise ValueError(
                "the answerability gate needs sentence-transformers: uv sync --extra answerability"
            ) from err
        try:  # identity: the thresholds are raw logits, and the default activation is a sigmoid
            self._identity = torch.nn.Identity()
            self._model = CrossEncoder(
                str(self.model_dir), device="cpu", max_length=MAX_LENGTH,
                activation_fn=self._identity, local_files_only=True,
            )  # fmt: skip
            self.score("warm-up", ["warm-up"])
        except (OSError, ValueError, RuntimeError, KeyError) as err:
            self._model = None
            raise ValueError(f"cannot load the answerability model: {type(err).__name__}") from err

    def score(self, question: str, texts: list[str]) -> list[float]:
        self.load()
        out = self._model.predict(
            [(question, t) for t in texts], batch_size=len(texts),
            show_progress_bar=False, activation_fn=self._identity,
        )  # fmt: skip
        return [float(x) for x in out]


class ScorerGate:
    """Runs a Scorer one request at a time (tokenizers are not thread-safe) within the deadline."""

    def __init__(self, scorer: Scorer, min_logit: float):
        self.scorer, self.min_logit = scorer, min_logit
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="answerability")

    def passes(self, question: str, hits: list[Hit], timeout: float) -> bool:
        texts = [pair_text(h.title, h.heading_path, h.text) for h in hits[:GATE_SPANS]]
        future = self._pool.submit(self.scorer.score, question, texts)
        if not wait([future], max(timeout, 0)).done:
            future.cancel()  # shortcut: a scorer already running cannot be stopped; it holds the
            raise DeadlineExceeded  # one worker, so later requests end as deadline until it returns
        scores = future.result()  # a scorer error re-raises here: fail closed, never found
        if len(scores) != len(texts) or not all(math.isfinite(s) for s in scores):
            raise ValueError("the scorer returned bad scores")  # NaN would pass a < test
        return max(scores) >= self.min_logit


def load_gate(cfg: Provider, scorer: Scorer | None = None) -> ScorerGate | None:
    """None when provider.answerability is unset. Raises ValueError when it is set but unusable."""
    gate = cfg.answerability
    if gate is None:
        return None
    try:
        manifest = json.loads((Path(gate.model_dir) / MANIFEST).read_text())
    except (OSError, ValueError) as err:
        raise ValueError(f"{gate.model_dir} has no readable {MANIFEST}: build it first") from err
    expected = {
        "base": gate.calibrated_base,
        "min_score": cfg.min_score,
        "embedding_model": cfg.calibrated_model,
    }  # the threshold only means something behind the dense gate it was measured with
    for key, want in expected.items():
        if manifest.get(key) != want:
            raise ValueError(f"provider.answerability was built for another {key}: rebuild it")
    if scorer is None:
        scorer = CrossEncoderScorer(gate.model_dir)
        scorer.load()
    return ScorerGate(scorer, gate.min_logit)

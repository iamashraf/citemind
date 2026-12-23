"""The optional answerability gate: a trained cross-encoder that asks "does this span answer it?".

Dense similarity cannot tell a question a span covers from one it only shares words with. The gate
scores (question, span) pairs and passes a request when the best of the top two spans reaches
min_logit. Everything the build measured depends on the exact text, length and RAW logits used
here, so the build imports pair_text and the constants from this module.
"""

import hashlib
import json
import logging
import math
import queue
import threading
import time
from concurrent.futures import Future, wait
from pathlib import Path
from typing import Protocol

from citemind.config import Provider
from citemind.provider.calibrate import LABELS
from citemind.provider.server.ground import GATE_SPANS, DeadlineExceeded, Hit
from citemind.provider.spans import Span, evidence_sha256

log = logging.getLogger("citemind.provider")
BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
MAX_LENGTH = 384  # tokens per pair
TEXT_CHARS = 1800  # of a span, before tokenising
MANIFEST = "manifest.json"
STALL_S = 10.0  # a scorer busy this long on one call is hung: a real call takes well under a second


class Scorer(Protocol):
    def score(self, question: str, texts: list[str]) -> list[float]:
        """One raw logit per text, in order. Raises on any failure."""
        ...


def corpus_sha256(spans: list[Span]) -> str:
    """Hash of the spans the gate was built on: the build writes it, the server compares it."""
    lines = sorted(f"{s.doc_id}#s{s.n} {evidence_sha256(s.text)}" for s in spans)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def gate_spans(spans: list[Span]) -> list[Span]:
    """The spans the build trains on: public-tier labels only, nothing superseded."""
    return [s for s in spans if s.labels and s.labels <= LABELS and not s.superseded_by]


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
        except Exception as err:  # transformers raises many types (SafetensorError, ImportError)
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
    """Runs a Scorer one request at a time (tokenizers are not thread-safe) within the deadline.

    The worker is a daemon thread, so a scorer that hangs for good never blocks the exit. While it
    is busy past STALL_S the gate answers at once with an error (a 503), so the host's breaker
    opens instead of every request waiting out its own deadline. With one worker, the gate serves
    one request at a time whatever limits.max_concurrency says: see the README.
    """

    def __init__(self, scorer: Scorer, min_logit: float, corpus_sha256: str | None = None):
        self.scorer, self.min_logit, self.corpus_sha256 = scorer, min_logit, corpus_sha256
        self._jobs: queue.Queue[tuple[Future, str, list[str]] | None] = queue.Queue()
        self._busy_since: float | None = None
        self._stalled = False
        threading.Thread(target=self._work, name="answerability", daemon=True).start()

    def _work(self) -> None:
        while job := self._jobs.get():
            future, question, texts = job
            if not future.set_running_or_notify_cancel():
                continue  # its caller gave up while it waited
            self._busy_since = time.monotonic()
            try:
                future.set_result(self.scorer.score(question, texts))
            except Exception as err:  # the caller re-raises it: fail closed
                future.set_exception(err)
            finally:
                self._busy_since = None

    def _check_stalled(self) -> None:
        since = self._busy_since
        stalled = since is not None and time.monotonic() - since > STALL_S
        if stalled and not self._stalled:
            log.error(
                "answerability scorer busy for over %.0f s: answering 503 until it returns", STALL_S
            )
        elif self._stalled and not stalled:
            log.warning("answerability scorer is back")
        self._stalled = stalled
        if stalled:
            raise RuntimeError("the answerability scorer is stalled")

    def passes(self, question: str, hits: list[Hit], timeout: float) -> bool:
        self._check_stalled()
        texts = [pair_text(h.title, h.heading_path, h.text) for h in hits[:GATE_SPANS]]
        future: Future = Future()
        self._jobs.put((future, question, texts))
        if not wait([future], max(timeout, 0)).done:
            future.cancel()  # shortcut: a scorer already running cannot be stopped; later requests
            raise DeadlineExceeded  # end as deadline until it returns, or as 503 after STALL_S
        scores = future.result()  # a scorer error re-raises here: fail closed, never found
        if len(scores) != len(texts) or not all(math.isfinite(s) for s in scores):
            raise ValueError("the scorer returned bad scores")  # NaN would pass a < test
        return max(scores) >= self.min_logit

    def warn_if_corpus_differs(self, spans: list[Span]) -> None:
        """At start: the threshold was measured on the corpus the manifest names."""
        if self.corpus_sha256 and corpus_sha256(gate_spans(spans)) != self.corpus_sha256:
            log.warning("the served corpus differs from the one the answerability gate was built "
                        "on: re-run citemind answerability build")  # fmt: skip

    def close(self) -> None:
        """Drops the queued work and lets the worker end. Never waits for a running scorer."""
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            if job:
                job[0].cancel()
        self._jobs.put(None)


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
    if manifest.get("min_logit") != gate.min_logit:  # the threshold is frozen by the build
        raise ValueError("provider.answerability.min_logit differs from the build's manifest")
    if scorer is None:
        scorer = CrossEncoderScorer(gate.model_dir)
        scorer.load()
    return ScorerGate(scorer, gate.min_logit, manifest.get("corpus_sha256"))

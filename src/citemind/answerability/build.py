"""citemind answerability build: questions, pairs, out-of-fold cleaning, threshold, final model.

Each heavy step is a flag. The functions take their model clients as arguments, so the whole
sequence runs on fakes in the tests.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from citemind.answerability import calibrate, cv, pairs, questions
from citemind.answerability.paths import refuse_eval_paths
from citemind.config import Config
from citemind.llm import Embedder
from citemind.provider.answerability import BASE_MODEL, MANIFEST
from citemind.provider.calibrate import LABELS
from citemind.provider.snapshot import read_folder
from citemind.provider.spans import Span, evidence_sha256, split_spans

log = logging.getLogger("citemind.answerability")
QUESTIONS = "questions.json"
ABOUT = (
    "Synapse is a UK retail bank (current accounts, credit cards, loans, mortgages, overdrafts, "
    "savings, international payments)."
)
BATCH = 32


@dataclass(frozen=True)
class Built:
    min_logit: float
    corpus_sha256: str
    counts: dict[str, int]
    rates: dict[str, float]  # out-of-fold found rates at min_logit, behind the dense gate


def corpus_sha256(spans: list[Span]) -> str:
    lines = sorted(f"{questions.span_id(s)} {evidence_sha256(s.text)}" for s in spans)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _embed(embedder: Embedder, texts: list[str]) -> np.ndarray:
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        out += embedder.embed(texts[i : i + BATCH])
    return pairs.unit(out)


def build(
    cfg: Config,
    work: Path,
    out: Path,
    embedder: Embedder,
    generator: questions.Generator | None = None,
    trainer: cv.Trainer | None = None,
    about: str = ABOUT,
    folds: int = cv.FOLDS,
) -> Built | None:
    """Writes work/questions.json when a generator is given, and out/ when a trainer is given.

    Never reads evaluation questions: the paths are refused, and the only inputs are the corpus
    and what the generator wrote from it. Returns None when there is no trainer.
    """
    refuse_eval_paths(cfg.corpus.path, work, out)
    min_score = cfg.provider.min_score
    if min_score is None:
        raise ValueError("provider.min_score is unset: run citemind calibrate first")
    records, _ = read_folder(Path(cfg.corpus.path))
    spans = [
        s for r in records for s in split_spans(r)
        if s.labels and s.labels <= LABELS and not s.superseded_by
    ]  # fmt: skip
    if generator:  # first, so the generator is unloaded before the embedder loads
        raw, failed = questions.generate(generator, spans, about)
        work.mkdir(parents=True, exist_ok=True)
        (work / QUESTIONS).write_text(json.dumps(raw))
        if failed:
            log.warning("%d prompts gave no usable reply", failed)
    if trainer is None:
        return None
    try:
        raw = json.loads((work / QUESTIONS).read_text())
    except OSError as err:
        raise ValueError(f"{work / QUESTIONS} is missing: run with --generate first") from err
    rows = pairs.clean_questions(raw)
    all_pairs, retr = pairs.build_pairs(
        rows,
        _embed(embedder, [r["q"] for r in rows]),
        spans,
        _embed(embedder, [s.embed_text for s in spans]),
        min_score,
        np.random.default_rng(7),
    )
    first = cv.cross_validate(all_pairs, retr, trainer, folds)
    cleaned = calibrate.clean(all_pairs, retr, first)
    retr, kept = cleaned.retr, cleaned.pairs
    second = cv.cross_validate(kept, retr, trainer, folds)  # the scores the threshold comes from
    min_logit = calibrate.freeze_min_logit(retr, second, min_score, cleaned.mislabelled)
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)  # weights without their manifest never load
    trainer.fit(kept).save(out)
    digest = corpus_sha256(spans)
    (out / MANIFEST).write_text(json.dumps({
        "base": BASE_MODEL, "min_logit": min_logit, "min_score": min_score,
        "embedding_model": cfg.rag.embedding_model, "corpus_sha256": digest,
    }, indent=1))  # fmt: skip
    counts = {"questions": len(rows), "pairs": len(all_pairs), "pairs_kept": len(kept),
              "answerable_dropped": len(cleaned.mislabelled),
              "near_miss_dropped": len(cleaned.answered)}  # fmt: skip
    return Built(
        min_logit, digest, counts, calibrate.found_rates(retr, second, min_score, min_logit)
    )


def config_block(cfg: Config, out: Path, built: Built) -> str:
    """The YAML to paste under provider: in config.yaml."""
    return "\n".join([
        "provider:",
        "  answerability:",
        f"    model_dir: {out}",
        f"    min_logit: {built.min_logit}",
        f"    calibrated_base: {BASE_MODEL}",
        f"  # built for min_score {cfg.provider.min_score}, corpus sha256 {built.corpus_sha256}",
    ])  # fmt: skip

"""Build MLX training files, run LoRA training, and check closed-book recall."""

import json
import math
import random
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from citemind.config import DEFAULT_PATH, Config
from citemind.generate.dedupe import similar, words
from citemind.generate.records import QA, read_qa
from citemind.memory_state import corpus_hash

Runner = Callable[..., Any]
# (model path or HF id, adapter dir or None, system prompt, questions) -> one reply each
Answerer = Callable[[str, str | None, str, list[str]], list[str]]

CHECK_SIZE = 100
GATE = 0.8
NEAR_F1 = 0.8  # token overlap that counts as the same answer
VALID_FRACTION = 0.1
SAME_FACT = 0.5  # question word overlap above which two rows can be phrasings of one fact


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def near_match(a: str, b: str) -> bool:
    """Exact after normalizing, or token F1 of at least NEAR_F1."""
    ta, tb = _tokens(a), _tokens(b)
    if ta == tb:
        return True
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if not common:
        return False
    p, r = common / len(tb), common / len(ta)
    return 2 * p * r / (p + r) >= NEAR_F1


def _names(question: str) -> frozenset[str]:
    """Capitalised words and numbers after the first word: which product, edition or amount."""
    return frozenset(re.findall(r"\b[A-Z]\w*|\d[\d,.]*", question.partition(" ")[2]))


def split(qa: list[QA]) -> tuple[list[QA], list[QA]]:
    """Hold out one phrasing of a fact, never the whole fact.

    Rows share a fact only if they have the same answer, source chunks and names, and similar
    question words: "Free" answers many different questions. If no fact has two phrasings, valid
    repeats a few train rows so MLX still gets a file.
    """
    # shortcut: word overlap cannot tell two near-identical questions apart; a fact id from
    # generation would, if this ever loses facts again.
    facts: dict[tuple, list[QA]] = defaultdict(list)
    for r in qa:
        key = (tuple(sorted(r.source_chunks)), " ".join(_tokens(r.answer)), _names(r.question))
        facts[key].append(r)
    multi = []
    for rows in facts.values():
        for r in reversed(rows):
            if any(
                similar(words(r.question), words(s.question), SAME_FACT) for s in rows if s != r
            ):
                multi.append(r)
                break
    rng = random.Random(0)
    rng.shuffle(multi)
    held = multi[: max(1, int(len(qa) * VALID_FRACTION))]
    held_ids = {r.id for r in held}
    train = [r for r in qa if r.id not in held_ids]
    if not held:
        held = rng.sample(train, min(len(train), max(1, int(len(train) * VALID_FRACTION))))
    return train, held


def _chat(r: QA, system: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": r.question},
        {"role": "assistant", "content": r.answer},
    ]
    return json.dumps({"messages": messages})


def write_files(qa: list[QA], system: str, data_dir: Path) -> tuple[int, int]:
    train, valid = split(qa)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("valid", valid)):
        (data_dir / f"{name}.jsonl").write_text("".join(_chat(r, system) + "\n" for r in rows))
    return len(train), len(valid)


def mlx_answers(model: str, adapter: str | None, system: str, questions: list[str]) -> list[str]:
    """Greedy replies from MLX. Imported late: MLX is slow to load and absent from tests."""
    from mlx_lm import generate, load

    net, tok = load(model, adapter_path=adapter)
    out = []
    for q in questions:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
        out.append(generate(net, tok, prompt=prompt, max_tokens=100).strip())
    return out


# MLX does not divide the LoRA update by rank. Scale 20 at rank 64 diverged (loss stuck near 5);
# scale 2 learned (loss 5.0 to 1.9 in 300 steps).
LORA_SCALE = 2.0


def lora_command(cfg: Config, run_dir: Path, n_train: int) -> list[str]:
    """Flags checked against `mlx_lm.lora --help` (mlx-lm 0.32.2). Rank has no flag, so it
    goes through the -c YAML file, which also sets LoRA scale and dropout."""
    t = cfg.train
    steps_per_epoch = math.ceil(n_train / t.batch_size)
    (run_dir / "mlx.yaml").write_text(
        yaml.safe_dump(
            {"lora_parameters": {"rank": t.lora_rank, "scale": LORA_SCALE, "dropout": 0.0}}
        )
    )
    return [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", cfg.memory.base_model,
        "--train",
        "--data", str(run_dir / "data"),
        "--adapter-path", str(run_dir / "adapter"),
        "-c", str(run_dir / "mlx.yaml"),
        "--fine-tune-type", t.fine_tune_type,
        "--num-layers", "-1",
        "--mask-prompt",
        "--batch-size", str(t.batch_size),
        "--iters", str(t.epochs * steps_per_epoch),
        "--learning-rate", str(t.learning_rate),
        "--max-seq-length", str(t.max_seq_length),
        "--steps-per-eval", str(steps_per_epoch),
        "--save-every", str(steps_per_epoch),
        "--val-batches", "-1",
    ]  # fmt: skip


def recall_check(
    cfg: Config, run_dir: Path, qa: list[QA], answerer: Answerer = mlx_answers
) -> dict[str, Any]:
    """Ask 100 training questions with no context and compare to the stored answers."""
    sample = random.Random(0).sample(qa, min(CHECK_SIZE, len(qa)))
    replies = answerer(
        cfg.memory.base_model,
        str(run_dir / "adapter"),
        cfg.memory.system_prompt,
        [r.question for r in sample],
    )
    norm = lambda s: " ".join(_tokens(s))  # noqa: E731
    exact = sum(norm(r.answer) == norm(a) for r, a in zip(sample, replies, strict=True))
    misses = [
        {"question": r.question, "expected": r.answer, "got": a}
        for r, a in zip(sample, replies, strict=True)
        if not near_match(r.answer, a)
    ]
    near = len(sample) - len(misses)
    recall = near / len(sample)
    return {
        "checked": len(sample),
        "exact": exact,
        "near": near,
        "recall": recall,
        "gate": GATE,
        "passed": recall >= GATE,
        "misses": misses,
    }


def _commit() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def run(
    cfg: Config,
    qa_path: Path,
    runs_dir: Path,
    config_path: Path = DEFAULT_PATH,
    runner: Runner = subprocess.run,
    answerer: Answerer = mlx_answers,
    types: set[str] | None = None,
) -> dict[str, Any]:
    qa = read_qa(qa_path) if qa_path.exists() else []
    if types:  # train in phases: only these pair types
        qa = [r for r in qa if r.type.value in types]
    if not qa:
        raise ValueError(f"{qa_path} has no pairs, run citemind gen first")
    run_dir = runs_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(config_path.read_text())
    (run_dir / "commit.txt").write_text(_commit() + "\n")
    n_train, n_valid = write_files(qa, cfg.memory.system_prompt, run_dir / "data")
    cmd = lora_command(cfg, run_dir, n_train)
    with (run_dir / "train.log").open("w") as log:
        runner(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    metrics = {"run": run_dir.name, "train_pairs": n_train, "valid_pairs": n_valid}
    metrics["types"] = sorted(types) if types else "all"
    metrics["corpus_hash"] = corpus_hash(Path(cfg.corpus.path))
    metrics |= recall_check(cfg, run_dir, qa, answerer)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics

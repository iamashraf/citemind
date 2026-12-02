"""Fuse a trained adapter, register it in Ollama as the Memory, and smoke test it."""

import json
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from memo.config import Config
from memo.llm import OllamaClient
from memo.train import Answerer, Runner, mlx_answers, near_match

SMOKE_SIZE = 20
SMOKE_MIN_AGREE = 18


def fuse(cfg: Config, run_dir: Path, runner: Runner) -> Path:
    """Flags checked against `mlx_lm.fuse --help`. Skipped when the fused folder exists."""
    fused = run_dir / "fused"
    if not (fused / "config.json").exists():
        runner(
            [
                sys.executable, "-m", "mlx_lm.fuse",
                "--model", cfg.memory.base_model,
                "--adapter-path", str(run_dir / "adapter"),
                "--save-path", str(fused),
            ],
            check=True,
        )  # fmt: skip
    return fused


def write_modelfile(cfg: Config, run_dir: Path, fused: Path) -> Path:
    path = run_dir / "Modelfile"
    system = cfg.memory.system_prompt
    path.write_text(f'FROM {fused.resolve()}\nSYSTEM """{system}"""\nPARAMETER temperature 0\n')
    return path


def smoke_test(
    cfg: Config, run_dir: Path, fused: Path, answerer: Answerer, ask_ollama: Callable[[str], str]
) -> dict[str, Any]:
    """Same training questions to MLX and to Ollama; count the pairs whose replies agree."""
    rows = [json.loads(line) for line in (run_dir / "data/train.jsonl").read_text().splitlines()]
    questions = [r["messages"][1]["content"] for r in rows]
    sample = random.Random(0).sample(questions, min(SMOKE_SIZE, len(questions)))
    mlx = answerer(str(fused), None, cfg.memory.system_prompt, sample)
    pairs = [
        {"question": q, "mlx": m, "ollama": ask_ollama(q)} for q, m in zip(sample, mlx, strict=True)
    ]
    agree = sum(near_match(p["mlx"], p["ollama"]) for p in pairs)
    required = min(SMOKE_MIN_AGREE, len(pairs))
    return {
        "checked": len(pairs),
        "agree": agree,
        "required": required,
        "passed": agree >= required,
        "pairs": pairs,
    }


def run(
    cfg: Config,
    run_dir: Path,
    runner: Runner = subprocess.run,
    answerer: Answerer = mlx_answers,
    ask_ollama: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    if not (run_dir / "adapter").exists():
        raise FileNotFoundError(f"no adapter in {run_dir}, run memo train first")
    fused = fuse(cfg, run_dir, runner)
    modelfile = write_modelfile(cfg, run_dir, fused)
    # ollama create replaces a model of the same name, so rerunning is safe
    runner(["ollama", "create", cfg.memory.ollama_name, "-f", str(modelfile)], check=True)
    if ask_ollama is None:
        client = OllamaClient(cfg.memory.ollama_name)

        def ask_ollama(q: str) -> str:
            msgs = [
                {"role": "system", "content": cfg.memory.system_prompt},
                {"role": "user", "content": q},
            ]
            return client.chat(msgs, temperature=0).strip()

    result = smoke_test(cfg, run_dir, fused, answerer, ask_ollama)
    (run_dir / "smoke.json").write_text(json.dumps(result, indent=2))
    return result

"""The build never reads evaluation questions: a measurement on them must stay a measurement."""

from pathlib import Path


def refuse_eval_paths(*paths: str | Path) -> None:
    """Raises ValueError for a path under an evals folder or data/eval (held-out rows included)."""
    for path in paths:
        parts = Path(path).resolve().parts
        if "evals" in parts or any(
            a == "data" and b == "eval" for a, b in zip(parts, parts[1:], strict=False)
        ):
            raise ValueError(f"refusing {path}: the answerability build never touches eval data")

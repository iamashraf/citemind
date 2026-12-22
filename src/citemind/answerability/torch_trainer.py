"""Trains the cross-encoder with plain torch, as the measured run did. Needs the extra.

Not exercised in CI: the tests use a fake Trainer. The recipe below is the measured one: MiniLM
L12, one logit, binary cross-entropy, AdamW, three epochs, warm-up then linear decay.
"""

import gc
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from citemind.provider.answerability import BASE_MODEL, MAX_LENGTH

EPOCHS, BATCH, LR, DECAY, SEED = 3, 16, 3e-5, 0.01, 3


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class TorchModel:
    def __init__(self, model, tokenizer, span_text: dict[str, str], dev: str):
        self.model, self.tokenizer, self.span_text, self.dev = model, tokenizer, span_text, dev

    def _encode(self, items: list[tuple[str, str]]):
        return self.tokenizer(
            [q for q, _ in items], [self.span_text[sid] for _, sid in items],
            truncation="only_second", max_length=MAX_LENGTH, padding=True, return_tensors="pt",
        ).to(self.dev)  # fmt: skip

    def predict(self, items: list[tuple[str, str]]) -> list[float]:
        self.model.eval()
        out: list[float] = []
        with torch.no_grad():
            for i in range(0, len(items), 32):
                logits = self.model(**self._encode(items[i : i + 32])).logits
                out += logits.squeeze(-1).float().cpu().tolist()
        return out

    def save(self, path: Path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


class TorchTrainer:
    """span_text maps a span id to its pair_text, the text the provider scores."""

    def __init__(self, span_text: dict[str, str], base: str = BASE_MODEL, epochs: int = EPOCHS):
        self.span_text, self.base, self.epochs, self.dev = span_text, base, epochs, device()

    def fit(self, pairs: list[dict]) -> TorchModel:
        gc.collect()  # the previous fold's model goes before the next one loads
        if self.dev == "mps":
            torch.mps.empty_cache()
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        tokenizer = AutoTokenizer.from_pretrained(self.base)
        net = AutoModelForSequenceClassification.from_pretrained(self.base, num_labels=1)
        model = TorchModel(net.to(self.dev), tokenizer, self.span_text, self.dev)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
        steps = self.epochs * -(-len(pairs) // BATCH)
        schedule = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(self.epochs):
            net.train()
            order = rng.permutation(len(pairs))
            for i in range(0, len(pairs), BATCH):
                batch = [pairs[j] for j in order[i : i + BATCH]]
                labels = torch.tensor(
                    [p["label"] for p in batch], dtype=torch.float, device=self.dev
                )
                logits = net(**model._encode([(p["q"], p["span"]) for p in batch])).logits
                loss_fn(logits.squeeze(-1), labels).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                schedule.step()
                opt.zero_grad()
        return model

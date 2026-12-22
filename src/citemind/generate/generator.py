"""Call the generator model for JSON, validate it, retry bad output, then skip."""

import json
import logging
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template
from typing import Any

import httpx

from citemind.corpus import Chunk
from citemind.llm import LLMClient

log = logging.getLogger(__name__)
PROMPTS_DIR = Path("prompts")
RETRY_PAUSE_S = 2.0


def load_prompt(name: str, **values: str) -> str:
    return Template((PROMPTS_DIR / f"{name}.txt").read_text()).substitute(values)


def earlier_text(chunks: list[Chunk]) -> dict[str, str]:
    """Map each chunk id to the text of the chunk before it in the same document, else "(none)"."""
    out, previous = {}, None
    for c in chunks:
        same = previous and previous.chapter == c.chapter
        out[c.chunk_id] = previous.text if same else "(none)"
        previous = c
    return out


def parse_pairs(obj: Any, key: str) -> list[dict[str, str]]:
    """Return the {question, answer} items under `key`; drop malformed items, not the call."""
    items = obj[key]
    if not isinstance(items, list):
        raise ValueError(f"{key} is not a list")
    return [
        i
        for i in items
        if isinstance(i, dict)
        and all(isinstance(i.get(k), str) and i[k].strip() for k in ("question", "answer"))
    ]


class Generator:
    def __init__(self, client: LLMClient, tries: int = 3, workers: int = 1):
        self.client = client
        self.tries = tries
        self.workers = workers
        self.skipped: list[str] = []

    def call[T](
        self,
        prompt: str,
        parse: Callable[[Any], T],
        *,
        temperature: float = 0.7,
        salt: int = 0,
    ) -> T | None:
        """Ask for JSON and run it through `parse`, which raises ValueError/KeyError/TypeError.

        Each try uses its own seed, so a retry is a new cache entry and a new sample.
        Pass a different `salt` to ask the same prompt again on purpose.
        """
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(self.tries):
            seed = salt * self.tries + attempt
            try:
                raw = self.client.chat(messages, json_mode=True, temperature=temperature, seed=seed)
                return parse(json.loads(raw))
            except (httpx.HTTPStatusError, httpx.TimeoutException) as err:
                error = err
                time.sleep(RETRY_PAUSE_S)  # Ollama 500s and timeouts are transient; give it a beat
            except (ValueError, KeyError, TypeError) as err:
                error = err
        log.warning("skipped after %d failed tries: %s", self.tries, error)
        self.skipped.append(f"{type(error).__name__}: {error} | ...{prompt[-80:]}")
        return None

    def map[A, B](self, fn: Callable[[A], B], items: Iterable[A]) -> list[B]:
        if self.workers == 1:
            return [fn(i) for i in items]
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(fn, items))

"""One chat interface over Ollama and OpenAI, plus an on-disk response cache."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol

import httpx

Messages = list[dict[str, str]]
TIMEOUT = 600.0
KEEP_ALIVE = re.compile(r"(\d+(\.\d+)?(ms|s|m|h))+")
MAX_REPLY_TOKENS = 8192  # stops runaway JSON output that would hit TIMEOUT


class LLMClient(Protocol):
    model: str

    def chat(self, messages: Messages, json_mode: bool = False, **opts: Any) -> str: ...


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str], timeout: float | None = None) -> list[list[float]]: ...


class OllamaClient:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        num_ctx: int = 8192,
        transport: httpx.BaseTransport | None = None,
        keep_alive: str | None = None,
    ):
        if keep_alive is not None and not (
            isinstance(keep_alive, str) and KEEP_ALIVE.fullmatch(keep_alive)
        ):
            raise ValueError("keep_alive needs units, such as 30m: a bare number is seconds")
        self.model = model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self._http = httpx.Client(base_url=base_url, timeout=TIMEOUT, transport=transport)

    def chat(self, messages: Messages, json_mode: bool = False, **opts: Any) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"num_ctx": self.num_ctx, "num_predict": MAX_REPLY_TOKENS, **opts},
        }
        if json_mode:
            body["format"] = "json"
        if self.keep_alive:
            body["keep_alive"] = self.keep_alive
        resp = self._http.post("/api/chat", json=body)
        resp.raise_for_status()
        data = resp.json()
        if data.get("done_reason") == "length":  # raised before CachedClient stores it
            raise ValueError("reply hit the length cap")
        return data["message"]["content"]

    def unload(self) -> None:
        """Free the model's memory now (Ollama: an empty chat with keep_alive 0s)."""
        body = {"model": self.model, "messages": [], "keep_alive": "0s"}
        self._http.post("/api/chat", json=body).raise_for_status()

    def embed(self, texts: list[str], timeout: float | None = None) -> list[list[float]]:
        # no setting: -1, a number, which Ollama reads as "keep loaded" (a string needs units)
        body: dict[str, Any] = {
            "model": self.model,
            "input": texts,
            "keep_alive": self.keep_alive or -1,
        }
        resp = self._http.post(
            "/api/embed",
            json=body,
            timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]


class OpenAIClient:
    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        transport: httpx.BaseTransport | None = None,
    ):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.model = model
        self._http = httpx.Client(
            base_url=base_url,
            timeout=TIMEOUT,
            headers={"Authorization": f"Bearer {key}"},
            transport=transport,
        )

    def chat(self, messages: Messages, json_mode: bool = False, **opts: Any) -> str:
        body: dict[str, Any] = {"model": self.model, "messages": messages, **opts}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = self._http.post("/chat/completions", json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class CachedClient:
    """Replays stored responses so an interrupted run resumes without repeating calls."""

    def __init__(self, inner: LLMClient, cache_dir: Path = Path("cache")):
        self.inner = inner
        self.model = inner.model
        self.cache_dir = cache_dir

    def chat(self, messages: Messages, json_mode: bool = False, **opts: Any) -> str:
        payload = {"model": self.model, "messages": messages, "json_mode": json_mode, "opts": opts}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())["response"]
        response = self.inner.chat(messages, json_mode=json_mode, **opts)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")  # write then rename, so a kill never leaves a half entry
        tmp.write_text(json.dumps({**payload, "response": response}))
        tmp.replace(path)
        return response


def make_client(backend: str, model: str, num_ctx: int = 8192) -> LLMClient:
    if backend == "ollama":
        return OllamaClient(model, num_ctx=num_ctx)
    if backend == "openai":
        return OpenAIClient(model)
    raise ValueError(f"unknown backend: {backend}")

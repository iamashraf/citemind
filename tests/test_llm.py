import json
from pathlib import Path

import httpx
import pytest

from citemind.llm import MAX_REPLY_TOKENS, CachedClient, OllamaClient, OpenAIClient


class FakeClient:
    model = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, json_mode=False, **opts):
        self.calls += 1
        return f"answer {self.calls}"


MSGS = [{"role": "user", "content": "hi"}]


def test_cache_hit_skips_inner_call(tmp_path):
    inner = FakeClient()
    client = CachedClient(inner, tmp_path)
    assert client.chat(MSGS) == client.chat(MSGS) == "answer 1"
    assert inner.calls == 1


def test_interrupted_cache_write_leaves_no_corrupt_entry(tmp_path, monkeypatch):
    real = Path.write_text

    def dying_write(self, text, *a, **k):
        real(self, text[: len(text) // 2], *a, **k)
        raise OSError("killed mid-write")

    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", dying_write)
        with pytest.raises(OSError):
            CachedClient(FakeClient(), tmp_path).chat(MSGS)
    inner = FakeClient()
    assert CachedClient(inner, tmp_path).chat(MSGS) == "answer 1"
    assert inner.calls == 1


def test_cache_persists_across_instances(tmp_path):
    CachedClient(FakeClient(), tmp_path).chat(MSGS)
    inner = FakeClient()
    assert CachedClient(inner, tmp_path).chat(MSGS) == "answer 1"
    assert inner.calls == 0


@pytest.mark.parametrize(
    "other",
    [
        {"messages": [{"role": "user", "content": "bye"}]},
        {"json_mode": True},
        {"temperature": 0.5},
    ],
)
def test_cache_key_varies_with_inputs(tmp_path, other):
    inner = FakeClient()
    client = CachedClient(inner, tmp_path)
    client.chat(MSGS)
    client.chat(**{"messages": MSGS, **other})
    assert inner.calls == 2


def test_cache_key_varies_with_model(tmp_path):
    a, b = FakeClient(), FakeClient()
    b.model = "other"
    CachedClient(a, tmp_path).chat(MSGS)
    CachedClient(b, tmp_path).chat(MSGS)
    assert b.calls == 1


def test_ollama_request_shape():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "ok"}})

    client = OllamaClient("m", transport=httpx.MockTransport(handler))
    assert client.chat(MSGS, json_mode=True, temperature=0) == "ok"
    body = seen["body"]
    assert seen["path"] == "/api/chat"
    assert body["stream"] is False and body["think"] is False and body["format"] == "json"
    assert body["options"] == {"num_ctx": 8192, "num_predict": MAX_REPLY_TOKENS, "temperature": 0}


def test_openai_uses_env_key(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    client = OpenAIClient("m", transport=httpx.MockTransport(handler))
    assert client.chat(MSGS, json_mode=True) == "ok"


def test_openai_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAIClient("m")


def test_ollama_embed_request_shape():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]})

    client = OllamaClient("e", transport=httpx.MockTransport(handler))
    assert client.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert seen["path"] == "/api/embed"
    assert seen["body"] == {"model": "e", "input": ["a", "b"], "keep_alive": -1}


def test_ollama_rejects_a_reply_cut_off_by_the_length_cap():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": '{"a":'}, "done_reason": "length"})

    client = OllamaClient("m", transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="length cap"):
        client.chat(MSGS)

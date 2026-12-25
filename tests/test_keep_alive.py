"""keep_alive goes to Ollama as a string with units, and the warm-up call sends it."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from citemind.cli_provider import warm_up
from citemind.config import load_config
from citemind.llm import OllamaClient


@pytest.fixture
def ollama():
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            reply = {"embeddings": [[1.0, 0.0]], "message": {"content": "{}"}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", bodies
    server.shutdown()
    server.server_close()


def test_the_embed_request_carries_keep_alive_as_a_string(ollama):
    url, bodies = ollama
    OllamaClient("e", base_url=url, keep_alive="30m").embed(["a"])
    assert bodies[0]["keep_alive"] == "30m"


def test_warm_up_sends_one_embed_with_keep_alive(ollama):
    url, bodies = ollama
    warm_up(OllamaClient("e", base_url=url, keep_alive="30m"))
    assert len(bodies) == 1 and bodies[0]["keep_alive"] == "30m"


def test_an_embed_without_keep_alive_pins_the_model_with_minus_one(ollama):
    url, bodies = ollama
    OllamaClient("e", base_url=url).embed(["a"])
    assert bodies[0]["keep_alive"] == -1  # a number: Ollama reads a negative one as forever


def test_a_chat_without_keep_alive_does_not_pin_the_model(ollama):
    url, bodies = ollama
    OllamaClient("g", base_url=url).chat([{"role": "user", "content": "hi"}])
    assert "keep_alive" not in bodies[0]


@pytest.mark.parametrize("bad", [1800, "1800", "30", "m", "30 m", ""])
def test_a_keep_alive_without_units_is_refused(bad):
    with pytest.raises(ValueError, match="units"):
        OllamaClient("e", keep_alive=bad)


def test_warm_up_never_raises_when_ollama_is_down():
    warm_up(OllamaClient("e", base_url="http://127.0.0.1:1", keep_alive="30m"))


def test_the_shipped_config_leaves_embed_keep_alive_unset_and_has_the_span_cap():
    p = load_config().provider
    assert p.embed_keep_alive is None and p.limits.max_total_spans == 20_000


def test_the_chat_request_carries_keep_alive_and_unload_sends_zero(ollama):
    url, bodies = ollama
    client = OllamaClient("g", base_url=url, keep_alive="10m")
    client.chat([{"role": "user", "content": "hi"}])
    client.unload()
    assert bodies[0]["keep_alive"] == "10m"
    assert bodies[1] == {"model": "g", "messages": [], "keep_alive": "0s"}

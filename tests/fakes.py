"""Fake model clients shared by tests."""

WORDS = ["apple", "banana", "cherry"]


class FakeEmbedder:
    """One axis per word: a text embeds to the counts of each word in it."""

    def __init__(self, model="fake-embed"):
        self.model = model
        self.calls = 0

    def embed(self, texts, timeout=None):
        self.calls += 1
        return [[float(t.count(w)) + 0.01 for w in WORDS] for t in texts]


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.messages = None

    def chat(self, messages, json_mode=False, **opts):
        self.messages = messages
        return " The cherry. "


class FnLLM:
    """Replies with fn(prompt, opts); counts calls so tests can check for repeats."""

    model = "fn"

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def chat(self, messages, json_mode=False, **opts):
        self.calls += 1
        return self.fn(messages[-1]["content"], opts)

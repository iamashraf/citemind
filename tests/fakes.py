"""Fake model clients shared by tests."""

WORDS = ["apple", "banana", "cherry"]


class FakeEmbedder:
    """One axis per word: a text embeds to the counts of each word in it."""

    def __init__(self, model="fake-embed"):
        self.model = model
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[float(t.count(w)) + 0.01 for w in WORDS] for t in texts]


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.messages = None

    def chat(self, messages, json_mode=False, **opts):
        self.messages = messages
        return " The cherry. "

"""The build end to end on fakes: no model, no Ollama, no training."""

import json
import re
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from citemind.answerability import build as build_mod
from citemind.answerability import paths, questions
from citemind.cli import app
from citemind.config import Corpus, load_config
from citemind.provider.answerability import BASE_MODEL, MANIFEST, pair_text
from citemind.provider.snapshot import read_folder
from citemind.provider.spans import split_spans

REPO_CONFIG = Path(__file__).parents[2] / "config.yaml"
CFG = load_config(REPO_CONFIG)
TOPICS = {
    "cards": ["late fee", "annual fee", "credit limit"],
    "loans": ["fixed rate", "early repayment", "loan term"],
    "savings": ["interest paid", "withdrawal notice", "account opening"],
}


class FakeGenerator:
    """Writes a question from whatever the prompt shows, so each kind lands near its section."""

    model = "fake-llm"

    def __init__(self):
        self.unloaded = 0
        self.prompts = 0

    def chat(self, messages, json_mode=False, **opts):
        self.prompts += 1
        prompt = messages[0]["content"]
        if "NEAR-MISS" in prompt:
            title = re.search(r"Title: (.*)", prompt)[1]
            qs = [f"What does the {title} document say about hidden charge {i}?" for i in range(3)]
        elif "NOT about the topic" in prompt:
            qs = [f"Where is the nearest cafe called number {i}?" for i in range(3)]
        else:
            body = prompt.split("---\n")[1].split("\n")
            line = next(x for x in body if x and not x.startswith("#"))
            qs = [f"Tell me: {line} (case {i})?" for i in range(2)]
        return json.dumps({"questions": qs})

    def unload(self):
        self.unloaded += 1


class OverlapModel:
    """Scores a pair by the words they share: a stand-in for a trained cross-encoder."""

    def __init__(self, text):
        self.text = text

    def predict(self, items):
        words = lambda s: set(re.findall(r"\w+", s.lower()))  # noqa: E731
        return [10 * len(words(q) & words(self.text[s])) / len(words(q)) - 3 for q, s in items]

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.bin").write_text("fake")


class OverlapTrainer:
    def __init__(self, text):
        self.text, self.fits = text, 0

    def fit(self, data):
        self.fits += 1
        return OverlapModel(self.text)


@pytest.fixture
def corpus(write_docs, doc):
    files = {}
    for name, topics in TOPICS.items():
        sections = "\n".join(
            f"## {t.title()}\nThe {t} for {name} is stated here, see {t}.\n" for t in topics
        )
        files[f"{name}.md"] = doc(title=name.title(), body=sections)
    return write_docs(files)


@pytest.fixture
def cfg(corpus):
    return replace(CFG, corpus=Corpus(str(corpus), 1000, 100))


@pytest.fixture
def span_text(cfg):
    records, _ = read_folder(Path(cfg.corpus.path))
    return {
        f"{s.doc_id}#s{s.n}": pair_text(s.title, " > ".join(s.heading_path), s.text)
        for r in records
        for s in split_spans(r)
    }


def test_generate_then_train_writes_the_model_manifest_and_a_config_block(
    cfg, embedder, tmp_path, span_text
):
    gen, trainer = FakeGenerator(), OverlapTrainer(span_text)
    work, out = tmp_path / "work", tmp_path / "out"
    assert build_mod.build(cfg, work, out, embedder, generator=gen) is None
    raw = json.loads((work / build_mod.QUESTIONS).read_text())
    assert {r["kind"] for r in raw} == {"ans", "near", "oos"} and gen.unloaded == 1

    built = build_mod.build(cfg, work, out, embedder, trainer=trainer, folds=3)
    manifest = json.loads((out / MANIFEST).read_text())
    assert manifest == {
        "base": BASE_MODEL, "min_logit": built.min_logit, "min_score": CFG.provider.min_score,
        "embedding_model": CFG.rag.embedding_model, "corpus_sha256": built.corpus_sha256,
    }  # fmt: skip
    assert (out / "model.bin").exists() and trainer.fits == 3 + 3 + 1  # two CVs and the final fit
    block = build_mod.config_block(cfg, out, built)
    assert f"min_logit: {built.min_logit}" in block and built.corpus_sha256 in block
    assert f"calibrated_base: {BASE_MODEL}" in block
    assert 0 <= built.counts["gate_spans_held_out_pct"] <= 100
    assert built.rates["answerable"] > 0 and built.counts["pairs_kept"] <= built.counts["pairs"]


def test_the_corpus_hash_follows_the_text(cfg, corpus):
    def digest():
        recs, _ = read_folder(corpus)
        return build_mod.corpus_sha256([s for r in recs for s in split_spans(r)])

    before = digest()
    assert digest() == before
    path = corpus / "cards.md"
    path.write_text(path.read_text().replace("late fee", "late charge"))
    assert digest() != before


def test_training_without_questions_says_to_generate_first(cfg, embedder, tmp_path, span_text):
    with pytest.raises(ValueError, match="--generate"):
        build_mod.build(
            cfg, tmp_path / "w", tmp_path / "o", embedder, trainer=OverlapTrainer(span_text)
        )


def test_the_generator_is_unloaded_even_when_it_fails(cfg, embedder, tmp_path):
    class Broken(FakeGenerator):
        def chat(self, *a, **k):
            raise RuntimeError("boom")

    gen = Broken()
    with pytest.raises(RuntimeError):
        build_mod.build(cfg, tmp_path / "w", tmp_path / "o", embedder, generator=gen)
    assert gen.unloaded == 1


def test_a_failing_unload_does_not_hide_the_error_that_came_first(cfg, embedder, tmp_path):
    class Broken(FakeGenerator):
        def chat(self, *a, **k):
            raise RuntimeError("boom")

        def unload(self):
            raise httpx.ConnectError("ollama is down")

    with pytest.raises(RuntimeError, match="boom"):
        build_mod.build(cfg, tmp_path / "w", tmp_path / "o", embedder, generator=Broken())


def test_a_bad_reply_is_retried_and_then_counted_not_fatal():
    class Flaky(FakeGenerator):
        def chat(self, *a, **k):
            self.prompts += 1
            return "not json" if self.prompts < questions.TRIES else '{"questions": ["Why?", 3]}'

    gen = Flaky()
    assert questions.ask(gen, "p", 0.5) == ["Why?"] and gen.prompts == questions.TRIES
    always = FakeGenerator()
    always.chat = lambda *a, **k: "{}"
    assert questions.ask(always, "p", 0.5) is None


@pytest.mark.parametrize("bad", ["evals/data/questions.jsonl", "data/eval/answers_tune.jsonl",
                                 "x/evals/y", "data/eval/answers_heldout.jsonl"])  # fmt: skip
def test_eval_paths_are_refused(bad, tmp_path):
    with pytest.raises(ValueError, match="never touches eval data"):
        paths.refuse_eval_paths(tmp_path / "ok", tmp_path / bad)


def test_other_paths_pass(tmp_path):
    paths.refuse_eval_paths(tmp_path / "data" / "provider" / "answerability", "corpus/synapse-docs")


def test_the_build_refuses_an_eval_work_dir_before_reading_anything(cfg, embedder, tmp_path):
    with pytest.raises(ValueError, match="eval data"):
        build_mod.build(cfg, tmp_path / "data" / "eval", tmp_path / "o", embedder)


def run_cli(*args):
    return CliRunner().invoke(app, ["answerability", "build", "--config", str(REPO_CONFIG), *args])


def test_the_cli_needs_a_heavy_flag_and_reminds_about_compute(tmp_path):
    none = run_cli()
    assert none.exit_code == 2 and "--generate" in none.output
    refused = run_cli("--generate", "--out", str(tmp_path / "evals" / "o"))
    assert refused.exit_code == 1 and "compute.md" in refused.output
    assert "eval data" in refused.output


def test_ask_accepts_questions_wrapped_in_one_key_objects():
    class Wrapped:
        def chat(self, messages, json_mode=False, **opts):
            return json.dumps({"questions": [{"question": "Why?"}, {"text": "How?"}, "Who?", {"a": 1, "b": 2}]})

    assert questions.ask(Wrapped(), "p", 0.5) == ["Why?", "How?", "Who?"]

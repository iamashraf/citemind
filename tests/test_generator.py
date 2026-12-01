import json

import httpx
import pytest

from fakes import FnLLM
from memo.generate.generator import Generator, load_prompt, parse_pairs
from memo.generate.records import QA, QAType, build, is_clean, read_qa, write_qa
from memo.llm import CachedClient

GOOD = json.dumps({"qa_pairs": [{"question": "Who?", "answer": "Larcher"}]})


def pairs(obj):
    return parse_pairs(obj, "qa_pairs")


def test_valid_output_returned_after_one_call():
    llm = FnLLM(lambda p, o: GOOD)
    assert Generator(llm).call("p", pairs) == [{"question": "Who?", "answer": "Larcher"}]
    assert llm.calls == 1


@pytest.mark.parametrize(
    "bad", ["not json", "[]", '{"qa_pairs": "x"}', '{"other": []}', '{"qa_pairs": null}']
)
def test_invalid_shapes_are_rejected(bad):
    gen = Generator(FnLLM(lambda p, o: bad))
    assert gen.call("p", pairs) is None


def test_malformed_items_are_dropped_not_the_call():
    raw = json.dumps({"qa_pairs": [{"question": "q", "answer": " "}, {"question": 1}, "x"]})
    assert Generator(FnLLM(lambda p, o: raw)).call("p", pairs) == []


def test_retry_uses_a_new_seed_then_succeeds():
    seeds = []

    def reply(prompt, opts):
        seeds.append(opts["seed"])
        return "oops" if len(seeds) < 3 else GOOD

    assert Generator(FnLLM(reply), tries=3).call("p", pairs)
    assert seeds == [0, 1, 2]


def test_gives_up_logs_and_records_skip(caplog):
    llm = FnLLM(lambda p, o: "oops")
    gen = Generator(llm, tries=2)
    assert gen.call("A" * 100 + "tail", pairs) is None
    assert llm.calls == 2 and len(gen.skipped) == 1
    assert "JSONDecodeError" in gen.skipped[0] and gen.skipped[0].endswith("A" * 76 + "tail")
    assert "skipped" in caplog.text


def test_cache_resume_replays_without_new_calls(tmp_path):
    llm = FnLLM(lambda p, o: "oops" if o["seed"] == 0 else GOOD)
    first = Generator(CachedClient(llm, tmp_path)).call("p", pairs)
    assert llm.calls == 2
    again = Generator(CachedClient(llm, tmp_path)).call("p", pairs)
    assert again == first and llm.calls == 2


def test_map_keeps_order_with_threads():
    gen = Generator(FnLLM(lambda p, o: GOOD), workers=4)
    assert gen.map(lambda x: x * 2, range(10)) == [x * 2 for x in range(10)]


def test_load_prompt_substitutes_and_keeps_json_braces(tmp_path, monkeypatch):
    monkeypatch.setattr("memo.generate.generator.PROMPTS_DIR", tmp_path)
    (tmp_path / "t.txt").write_text('Read $text. Reply {"a": 1}')
    assert load_prompt("t", text="X") == 'Read X. Reply {"a": 1}'


@pytest.mark.parametrize(
    ("q", "a", "ok"),
    [
        ("Who owned the inn?", "Mr. Brown", True),
        ("What did Larcher do in chapter 3?", "x", False),
        ("Who is named in c_0042?", "x", False),
        ("Who?", "The passage says Brown", False),
        ("What does the narrator say?", "x", False),
        ("Who wrote the context?", "Smith", True),
        ("Where did he walk?", "Along the dim, narrow passage", True),
        ("Who is the author of the letter?", "Hale", False),
        ("What does the novel say?", "x", False),
        ("Who?", "As mentioned, Brown", False),
        ("Who?", "According to the text, Brown", False),
        ("Who?", "This passage names Brown", False),
        ("What did the young man ask?", "A loan", False),
        ("Why did the woman leave the room?", "Fear", False),
        ("Where does the passage lead?", "Outside", False),
        ("What did the old man give Larcher?", "A watch", True),
        ("Who is the man in the grey coat?", "Turl", False),
        ("Where did the man named Turl go?", "Home", True),
        ("Who gave the watch to the old man?", "Larcher", False),
        ("Who is a manager?", "Hale", True),
        ("Who met the strange man?", "the young man", False),
    ],
)
def test_is_clean(q, a, ok):
    assert is_clean(q, a) is ok


def test_build_drops_long_answers_and_refusals():
    rows = [
        ("Who found the key?", "Hale found it.", QAType.DIRECT, ["c_0001"]),
        ("What happened?", "word " * 41, QAType.DIRECT, ["c_0001"]),
        ("Who owned the ring?", "Hale does not mention a ring.", QAType.DIRECT, ["c_0001"]),
        ("Who is Hale?", "It does not say.", QAType.DIRECT, ["c_0001"]),
    ]
    assert [r.question for r in build(1, rows)] == ["Who found the key?"]


def test_jsonl_round_trip_and_atomic_write(tmp_path):
    rec = QA("p1_000001", "Q?", "A.", QAType.DIRECT, ["c_0001"], 1)
    path = tmp_path / "qa" / "pass1.jsonl"
    write_qa(path, [rec])
    assert read_qa(path) == [rec]
    assert json.loads(path.read_text())["pass"] == 1
    assert not path.with_suffix(".tmp").exists()


def _server_error():
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    return httpx.HTTPStatusError(
        "500", request=request, response=httpx.Response(500, request=request)
    )


def test_server_error_is_retried_like_bad_output(monkeypatch):
    monkeypatch.setattr("memo.generate.generator.RETRY_PAUSE_S", 0)

    def reply(prompt, opts):
        if opts["seed"] == 0:
            raise _server_error()
        return GOOD

    assert Generator(FnLLM(reply), tries=3).call("p", pairs)


def test_persistent_server_error_skips_instead_of_aborting(monkeypatch):
    monkeypatch.setattr("memo.generate.generator.RETRY_PAUSE_S", 0)

    def reply(prompt, opts):
        raise _server_error()

    gen = Generator(FnLLM(reply), tries=2)
    assert gen.call("p", pairs) is None
    assert len(gen.skipped) == 1


def test_timeout_is_retried_then_skipped(monkeypatch):
    monkeypatch.setattr("memo.generate.generator.RETRY_PAUSE_S", 0)

    def reply(prompt, opts):
        raise httpx.ReadTimeout("slow")

    gen = Generator(FnLLM(reply), tries=2)
    assert gen.call("p", pairs) is None
    assert len(gen.skipped) == 1

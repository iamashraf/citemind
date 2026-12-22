import json

from citemind.config import load_config
from citemind.executive import NO_ANSWER, run_executive
from fakes import FnLLM

CFG = load_config()


def scripted(*replies):
    """Executive that returns the given replies in order (dicts are JSON-encoded)."""
    it = iter(replies)
    return FnLLM(lambda p, o: (lambda r: r if isinstance(r, str) else json.dumps(r))(next(it)))


def memory():
    return FnLLM(lambda p, o: f"reply to {p}")


def cfg(subs=6, follow=8):
    c = load_config()
    c.executive.max_sub_questions, c.executive.max_follow_ups = subs, follow
    return c


def test_three_stages_in_order_with_trace():
    ex = scripted(
        {"questions": ["Who owns the inn?", "Who found the letter?"]},
        {"ask": "Who is the innkeeper's employer?"},
        {"done": True, "entity": "Hale"},
        {"ask": "Does Hale employ the finder?"},
        {"answer": "Hale."},
    )
    mem = memory()
    result = run_executive("q", CFG, ex, mem)
    assert result["answer"] == "Hale."
    assert [t["stage"] for t in result["trace"]] == ["grounding", "grounding", "entity", "answer"]
    first = result["trace"][0]
    assert first == {
        "stage": "grounding",
        "question": "Who owns the inn?",
        "reply": "reply to Who owns the inn?",
    }
    assert result["model_calls"] == 5 + 4 and mem.calls == 4
    assert result["latency_ms"] >= 0


def test_memory_gets_system_prompt_and_no_history():
    seen = []

    class Mem:
        model = "m"

        def chat(self, messages, json_mode=False, **opts):
            seen.append(messages)
            return "x"

    ex = scripted({"questions": ["a", "b"]}, {"done": True}, {"answer": "ok"})
    run_executive("q", CFG, ex, Mem())
    assert len(seen) == 2
    assert all(len(m) == 2 and m[0]["content"] == CFG.memory.system_prompt for m in seen)


def test_sub_question_budget_enforced():
    ex = scripted({"questions": ["a", "b", "c", "d"]}, {"done": True}, {"answer": "ok"})
    mem = memory()
    result = run_executive("q", cfg(subs=2), ex, mem)
    assert mem.calls == 2
    assert {"stage": "grounding", "note": "dropped 2 over budget"} in result["trace"]


def test_follow_up_budget_enforced():
    # The Executive asks forever; only 3 follow-ups may run, then it is told to answer.
    def fn(prompt, opts):
        if "Stage 1" in prompt:
            return json.dumps({"questions": ["a"]})
        return json.dumps({"answer": "forced"} if "No follow-up" in prompt else {"ask": "more?"})

    llm = FnLLM(lambda p, o: fn(p, o))
    llm.chat = lambda messages, json_mode=False, **o: fn(
        messages[0]["content"] + messages[-1]["content"], o
    )
    mem = memory()
    result = run_executive("q", cfg(follow=3), llm, mem)
    assert mem.calls == 1 + 3
    assert result["answer"] == "forced"


def test_malformed_reply_retried_once():
    ex = scripted("not json", {"questions": ["a"]}, {"done": True}, {"answer": "ok"})
    result = run_executive("q", CFG, ex, memory())
    assert result["answer"] == "ok"
    assert any(t.get("error") for t in result["trace"])


def test_two_malformed_replies_end_the_stage_without_crash():
    ex = scripted("bad", "worse", {"done": True}, {"answer": "ok"})
    mem = memory()
    result = run_executive("q", CFG, ex, mem)
    assert mem.calls == 0 and result["answer"] == "ok"


def test_unusable_final_gives_no_answer():
    ex = scripted({"questions": ["a"]}, {"done": True}, "bad", "worse")
    assert run_executive("q", CFG, ex, memory())["answer"] == NO_ANSWER


def test_non_string_tool_args_are_ignored():
    ex = scripted({"questions": [1, None, "a"]}, {"ask": 5}, {"answer": "ok"})
    mem = memory()
    assert run_executive("q", CFG, ex, mem)["answer"] == "ok" and mem.calls == 1

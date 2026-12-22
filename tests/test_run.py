import json

import pytest
from typer.testing import CliRunner

from citemind import cli
from citemind.corpus import Chunk, write_chunks
from citemind.generate import records, run
from citemind.generate.dedupe import build_final, dedupe
from citemind.generate.generator import Generator
from citemind.generate.records import QA, QAType, read_qa
from citemind.llm import CachedClient
from fakes import FnLLM

CHUNKS = [
    Chunk("c_0001", "CH 1", 0, "Hale found a key."),
    Chunk("c_0002", "CH 1", 1, "Hale opened a door."),
    Chunk("c_0003", "CH 2", 2, "Orme lost a ring."),
]


def qa(id, question, answer="a"):
    return QA(id, question, answer, QAType.DIRECT, ["c_0001"], 3)


def test_dedupe_drops_near_duplicates_keeps_distinct():
    a = qa("1", "Who found the old brass key in the study at Hale House?")
    b = qa("2", "who found the old brass key in the study at Hale House")
    c = qa("3", "Who found the old brass key in the cellar at Hale House?")
    d = qa("4", "What did Orme lose?")
    assert [r.id for r in dedupe([a, b, c, d])] == ["1", "3", "4"]


def test_dedupe_catches_a_long_question_with_several_added_words():
    base = " ".join(f"w{i}" for i in range(25))
    a = qa("1", base)
    b = qa("2", base + " extra added words here")  # Jaccard 25/29 = 0.86
    assert [r.id for r in dedupe([a, b])] == ["1"]


def test_dedupe_keeps_a_same_question_with_a_different_answer():
    q = "What does Larcher say he will do if the woman asks someone else?"
    a = qa("1", q, "He will be insulted")
    b = qa("2", q, "Turn pale and seize her hand")
    c = qa("3", q, "He will be insulted.")
    assert [r.id for r in dedupe([a, b, c])] == ["1", "2"]


def test_build_final_merges_passes_dedupes_and_renumbers(tmp_path):
    records.write_qa(tmp_path / "pass3.jsonl", [qa("p1_000001", "Who found the key?")])
    records.write_qa(tmp_path / "pass4.jsonl", [qa("p4_000001", "Who found the key?")])
    records.write_qa(tmp_path / "pass5.jsonl", [qa("p5_000001", "What did Orme lose?")])
    final = build_final(tmp_path)
    assert [r.id for r in final] == ["qa_000001", "qa_000002"]
    assert read_qa(tmp_path / "final.jsonl") == final


def fake_model(prompt, opts):
    """Answers every pass's prompt with one plausible JSON reply."""
    if "is_self_contained" in prompt:
        return json.dumps({"is_self_contained": "Q-bad" not in prompt})
    if "not self-contained" in prompt:
        return json.dumps({"question": "Fixed question", "answer": "a"})
    if "Combine pairs" in prompt:
        return json.dumps(
            {"merged_pairs": [{"question": "Merged?", "answer": "m", "from": [1, 2]}]}
        )
    if "entity-surfacing" in prompt:
        return json.dumps({"entity_pairs": [{"question": f"Who {len(prompt)}?", "answer": "e"}]})
    if "anchor question" in prompt:
        return json.dumps({"cross_pairs": []})
    tag = "bad" if "stated outright" in prompt else "good"
    pairs = [{"question": f"Q-{tag} {prompt[-12:]}?", "answer": "a"}]
    return json.dumps({"qa_pairs": pairs})


def test_all_passes_write_files_and_report(tmp_path):
    report = run.run(Generator(FnLLM(fake_model)), CHUNKS, tmp_path)
    assert (tmp_path / "final.jsonl").exists()
    text = "\n".join(report)
    assert "pass 2:" not in text and not (tmp_path / "pass2.jsonl").exists()
    for needle in ("pass 1: 6", "pass 3 drop rate:", "pass 4:", "pass 5: 0", "final:"):
        assert needle in text
    assert "direct 3, indirect 3" in text


def test_pass_3_reads_pass_2_only_when_its_file_exists(tmp_path):
    run.run(Generator(FnLLM(fake_model)), CHUNKS, tmp_path, only=1)
    merged = QA("p2_000001", "What did Hale find and open?", "A key", QAType.MERGED, ["c_0001"], 2)
    records.write_qa(tmp_path / "pass2.jsonl", [merged])
    report = run.run(Generator(FnLLM(fake_model)), CHUNKS, tmp_path, only=3)
    assert "of 7" in "\n".join(report)


def verified(id, question, chunk):
    return QA(id, question, "Hale", QAType.DIRECT, [chunk], 3)


def test_pass_4_rows_go_through_the_standalone_check_once(tmp_path):
    records.write_qa(tmp_path / "pass3.jsonl", [verified("p3_1", "Who found the key?", "c_0001")])
    entity = {"entity_pairs": [
        {"question": "Q-bad who?", "answer": "e"},
        {"question": "Who kept the key?", "answer": "e"},
    ]}  # fmt: skip

    def model(prompt, opts):
        return json.dumps(entity) if "entity-surfacing" in prompt else fake_model(prompt, opts)

    llm = FnLLM(model)
    run.run(Generator(llm), CHUNKS, tmp_path, only=4)
    assert [r.question for r in read_qa(tmp_path / "pass4.jsonl")] == ["Who kept the key?"]
    assert llm.calls == 1 + 2  # the pass call, then one check per row and no fix calls


def test_pass_5_runs_through_run_and_drops_rows_that_fail_the_check(tmp_path):
    given = [
        verified("p3_1", "Who found the key?", "c_0001"),
        verified("p3_2", "What did Orme lose?", "c_0003"),
    ]
    records.write_qa(tmp_path / "pass3.jsonl", given)
    links = [
        {"type": "converging_clues", "question": "Who links the key and the ring?", "answer": "A"},
        {"type": "parallel_property", "question": "Q-bad both?", "answer": "A"},
    ]

    def model(prompt, opts):
        if "Anchor:" not in prompt:
            return fake_model(prompt, opts)
        anchored = "c_0001" in prompt.split("Anchor:")[1].split("Candidates:")[0]
        sources = ["c_0001", "c_0003"] if anchored else []
        return json.dumps({"cross_pairs": [{**item, "source_chunks": sources} for item in links]})

    report = run.run(Generator(FnLLM(model)), CHUNKS, tmp_path, only=5)
    out = read_qa(tmp_path / "pass5.jsonl")
    assert [(r.question, r.type, r.pass_no) for r in out] == [
        ("Who links the key and the ring?", QAType.CONVERGING_CLUES, 5)
    ]
    assert "pass 5: 1 (converging_clues 1)" in report
    assert [r.pass_no for r in read_qa(tmp_path / "final.jsonl")] == [3, 3, 5]


def test_single_pass_reads_previous_file(tmp_path):
    run.run(Generator(FnLLM(fake_model)), CHUNKS, tmp_path, only=1)
    assert len(read_qa(tmp_path / "pass1.jsonl")) == 6
    assert not (tmp_path / "pass2.jsonl").exists()
    run.run(Generator(FnLLM(fake_model)), CHUNKS, tmp_path, only=2)
    assert (tmp_path / "pass2.jsonl").exists()


class Stop(BaseException):
    pass


def test_interrupted_run_resumes_without_repeating_calls(tmp_path):
    reference = FnLLM(fake_model)
    run.run(Generator(CachedClient(reference, tmp_path / "ref_cache")), CHUNKS, tmp_path / "a")
    total = reference.calls

    stop_at = total // 2
    seen = []

    def dying(prompt, opts):
        seen.append(prompt)
        if len(seen) == stop_at:
            raise Stop
        return fake_model(prompt, opts)

    first = FnLLM(dying)
    with pytest.raises(Stop):
        run.run(Generator(CachedClient(first, tmp_path / "cache")), CHUNKS, tmp_path / "b")
    assert first.calls == stop_at

    resumed = FnLLM(fake_model)
    run.run(Generator(CachedClient(resumed, tmp_path / "cache")), CHUNKS, tmp_path / "b")
    assert resumed.calls == total - (stop_at - 1)  # the finished calls were replayed from cache
    assert read_qa(tmp_path / "b/final.jsonl") == read_qa(tmp_path / "a/final.jsonl")


def test_gen_command_prints_counts(tmp_path, monkeypatch):
    chunks = tmp_path / "chunks.jsonl"
    write_chunks(CHUNKS, chunks)
    monkeypatch.setattr(cli, "CHUNKS_PATH", chunks)
    monkeypatch.setattr(records, "QA_DIR", tmp_path / "qa")
    monkeypatch.setattr(cli, "make_client", lambda *a, **k: FnLLM(fake_model))
    monkeypatch.setattr(cli, "CachedClient", lambda inner: CachedClient(inner, tmp_path / "cache"))
    result = CliRunner().invoke(cli.app, ["gen", "--pass", "1"])
    assert result.exit_code == 0 and "pass 1: 6 (direct 3, indirect 3)" in result.output

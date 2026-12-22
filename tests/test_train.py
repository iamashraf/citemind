import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from citemind import cli, train
from citemind.config import load_config
from citemind.generate.records import QA, QAType, write_qa
from citemind.memory_state import corpus_hash

CFG = load_config()


def make_qa(n_facts=30, phrasings=2):
    return [
        QA(
            f"p3_{f}_{k}",
            f"Q{f} variant {'abcdef'[k]}?",
            f"Answer number {f}.",
            QAType.DIRECT,
            [f"c_{f}"],
            3,
        )
        for f in range(n_facts)
        for k in range(phrasings)
    ]


@pytest.fixture
def qa_file(tmp_path):
    path = tmp_path / "final.jsonl"
    write_qa(path, make_qa())
    return path


def test_split_never_holds_out_a_whole_fact():
    tr, va = train.split(make_qa())
    assert va and {r.id for r in tr}.isdisjoint(r.id for r in va)
    train_facts = {r.answer for r in tr}
    assert all(r.answer in train_facts for r in va)


@pytest.mark.parametrize(
    "questions",
    [
        ["What does a paper statement cost?", "How much is it to stop a cheque?"],
        [
            "What is the replacement card delivery charge on the Everyday account?",
            "What is the replacement card delivery charge on the Premier account?",
        ],
    ],
)
def test_split_keeps_different_facts_that_share_an_answer(questions):
    qa = [QA(f"x{i}", q, "Free", QAType.DIRECT, ["c_x"], 3) for i, q in enumerate(questions)]
    tr, _ = train.split(qa + make_qa())
    assert {r.id for r in tr} >= {"x0", "x1"}


def test_split_without_repeated_facts_still_gives_valid():
    tr, va = train.split(make_qa(phrasings=1))
    assert va and len(tr) == 30


def test_write_files_uses_chat_format(tmp_path):
    train.write_files(make_qa(), "SYS", tmp_path)
    row = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][0]["content"] == "SYS"
    assert (tmp_path / "valid.jsonl").read_text()


def test_near_match():
    assert train.near_match("The Red House.", "the red house")
    assert train.near_match("She lives in the old red house", "She lives in the old red house now")
    assert not train.near_match("Paris", "London")


def test_lora_command_flags(tmp_path):
    cmd = train.lora_command(CFG, tmp_path, 100)
    assert "--mask-prompt" in cmd and cmd[cmd.index("--iters") + 1] == str(CFG.train.epochs * 25)
    assert cmd[cmd.index("--num-layers") + 1] == "-1"
    assert (
        yaml.safe_load((tmp_path / "mlx.yaml").read_text())["lora_parameters"]["rank"]
        == CFG.train.lora_rank
    )


def run_train(tmp_path, qa_file, answerer, calls):
    cfg_copy = tmp_path / "config.yaml"
    cfg_copy.write_text(Path("config.yaml").read_text())

    def runner(cmd, **kw):
        calls.append(cmd)
        kw["stdout"].write("iter 1 loss 2.0\n")

    return train.run(CFG, qa_file, tmp_path / "runs", cfg_copy, runner, answerer)


def test_lora_command_can_ask_for_a_full_fine_tune(tmp_path):
    cfg = replace(CFG, train=replace(CFG.train, fine_tune_type="full"))
    cmd = train.lora_command(cfg, tmp_path, 100)
    assert cmd[cmd.index("--fine-tune-type") + 1] == "full"


def test_run_writes_run_dir_and_passes_gate(tmp_path, qa_file):
    truth = {r.question: r.answer for r in make_qa()}
    calls = []
    m = run_train(tmp_path, qa_file, lambda mo, ad, sy, qs: [truth[q] for q in qs], calls)
    d = tmp_path / "runs" / m["run"]
    assert all((d / f).exists() for f in ("config.yaml", "train.log", "metrics.json", "data"))
    assert m["checked"] == 60 and m["recall"] == 1.0 and m["passed"]
    assert json.loads((d / "metrics.json").read_text())["recall"] == 1.0
    assert calls[0][1:3] == ["-m", "mlx_lm.lora"]
    assert m["corpus_hash"] == corpus_hash(Path(CFG.corpus.path))


def test_run_reports_failed_gate(tmp_path, qa_file):
    m = run_train(tmp_path, qa_file, lambda mo, ad, sy, qs: ["wrong"] * len(qs), [])
    assert m["recall"] == 0 and not m["passed"] and len(m["misses"]) == 60


def test_run_trains_only_the_requested_types(tmp_path):
    rows = make_qa(n_facts=10, phrasings=2)
    rows += [QA("e1", "Which one?", "The entity.", QAType.ENTITY, ["c_1"], 4)]
    path = tmp_path / "final.jsonl"
    write_qa(path, rows)
    m = train.run(
        CFG, path, tmp_path / "runs", runner=lambda *a, **k: None,
        answerer=lambda mo, ad, sy, qs: ["x"] * len(qs), types={"direct"},
    )  # fmt: skip
    assert m["types"] == ["direct"] and m["train_pairs"] + m["valid_pairs"] == 20


def test_run_without_pairs_raises(tmp_path):
    with pytest.raises(ValueError):
        train.run(CFG, tmp_path / "missing.jsonl", tmp_path / "runs")


def test_train_cli_exits_nonzero_below_gate(monkeypatch):
    out = {"run": "r", "train_pairs": 1, "valid_pairs": 1, "near": 1, "checked": 10, "exact": 0}
    out |= {"recall": 0.1, "gate": 0.8, "passed": False}
    monkeypatch.setattr(cli.train_mod, "run", lambda *a, **k: out)
    res = CliRunner().invoke(cli.app, ["train"])
    assert res.exit_code == 1 and "FAIL" in res.output

import subprocess

import pytest

from citemind import serve, train
from citemind.config import load_config
from test_train import make_qa

CFG = load_config()


@pytest.fixture
def trained(tmp_path):
    run_dir = tmp_path / "r1"
    (run_dir / "adapter").mkdir(parents=True)
    train.write_files(make_qa(), CFG.memory.system_prompt, run_dir / "data")
    (run_dir / "memo-memory.gguf").write_bytes(b"gguf")
    return run_dir


def run_serve(run_dir, ollama):
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        if "mlx_lm.fuse" in cmd:
            (run_dir / "fused").mkdir(exist_ok=True)
            (run_dir / "fused" / "config.json").write_text("{}")

    result = serve.run(CFG, run_dir, runner, lambda m, a, s, qs: ["x"] * len(qs), ollama)
    return result, calls


def test_serve_creates_model_and_is_idempotent(trained):
    result, calls = run_serve(trained, lambda q: "x")
    assert result["agree"] == 20 and result["passed"]
    modelfile = (trained / "Modelfile").read_text()
    assert f"FROM {(trained / 'memo-memory.gguf').resolve()}" in modelfile
    assert "<|im_start|>assistant" in modelfile and "PARAMETER stop <|im_end|>" in modelfile
    assert CFG.memory.system_prompt in modelfile and "PARAMETER temperature 0" in modelfile
    assert calls[-1] == ["ollama", "create", "memo-memory", "-f", str(trained / "Modelfile")]
    assert "mlx_lm.fuse" in calls[0]
    _, again = run_serve(trained, lambda q: "x")  # fused folder exists: no second fuse
    assert not any("mlx_lm.fuse" in c for c in again)
    assert (trained / "smoke.json").exists()


def test_serve_smoke_fails_below_18(trained):
    answers = iter(["x"] * 17 + ["y"] * 3)
    result, _ = run_serve(trained, lambda q: next(answers))
    assert result["agree"] == 17 and not result["passed"]


def test_serve_needs_adapter(tmp_path):
    with pytest.raises(FileNotFoundError):
        serve.run(CFG, tmp_path)


def test_runner_failure_propagates(trained):
    def runner(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd)

    with pytest.raises(subprocess.CalledProcessError):
        serve.run(CFG, trained, runner, lambda *a: [], lambda q: "")


def test_serve_needs_a_gguf(trained):
    (trained / "memo-memory.gguf").unlink()
    with pytest.raises(FileNotFoundError, match="GGUF"):
        run_serve(trained, lambda q: "x")

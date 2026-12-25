import json

from typer.testing import CliRunner

from citemind import cli, cli_decline
from citemind.heldout import snapshot_hash
from fakes import FnLLM


def test_decline_command_checks_the_hash_and_writes_the_record(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "index.md").write_text("Fees. The late fee is 12 pounds.")
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps({"question": "Unrelated?"}) + "\n")
    monkeypatch.setattr(cli_decline, "HELD", [held])
    dev = tmp_path / "dev.jsonl"  # the default dev set is untracked data
    dev.write_text(json.dumps({"id": "d1", "question": "Is there a Gold card?"}) + "\n")
    monkeypatch.setattr(cli_decline, "DEV", dev)
    seen = {}

    def client(backend, model, num_ctx):
        seen["num_ctx"] = num_ctx
        return FnLLM(
            lambda p, o: (
                json.dumps({"questions": ["Does Synapse offer a Platinum travel card?"]})
                if "Passage:" in p
                else json.dumps({"verdicts": [{"id": "q1", "answered": False}]})
            )
        )

    monkeypatch.setattr(cli_decline, "make_client", client)
    monkeypatch.setattr(cli_decline, "CachedClient", lambda inner: inner)  # no cache folder
    args = ["decline", "--bundle", str(bundle), "--out", str(tmp_path / "out")]
    bad = CliRunner().invoke(cli.app, [*args, "--expect-hash", "0" * 64])
    assert bad.exit_code == 1 and "snapshot" in bad.output
    ok = CliRunner().invoke(cli.app, [*args, "--expect-hash", snapshot_hash(bundle)])
    assert ok.exit_code == 0 and "kept 1 of 1" in ok.output
    assert seen["num_ctx"] == 16384  # never raised
    record = json.loads((tmp_path / "out" / "record.json").read_text())
    assert record["exclusion_files"] and all(
        len(v["sha256"]) == 64 for v in record["exclusion_files"].values()
    )

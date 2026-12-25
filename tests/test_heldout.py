import hashlib
import json

from citemind.generate.records import QA, QAType
from citemind.heldout import drop_heldout, load_questions, snapshot_hash, stamp_exclusions


def qa(i, q):
    return QA(f"p_{i}", q, "a", QAType.DIRECT, ["c"], 3)


def test_drop_heldout_counts_by_source(tmp_path):
    f = tmp_path / "tune.jsonl"
    f.write_text(json.dumps({"question": "What is the CHAPS fee?"}) + "\n")
    held = load_questions([f])
    kept, removed = drop_heldout(
        [qa(1, "what is the chaps fee"), qa(2, "How old must I be?")], held
    )
    assert [p.id for p in kept] == ["p_2"]
    assert removed == {str(f): 1}


def test_snapshot_hash_follows_content_and_skips_dot_dirs(tmp_path):
    (tmp_path / "index.md").write_text("a")
    first = snapshot_hash(tmp_path)
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "x.md").write_text("zzz")
    assert snapshot_hash(tmp_path) == first
    (tmp_path / "index.md").write_text("b")
    assert snapshot_hash(tmp_path) != first


def test_stamp_exclusions_records_the_sha256_and_count_of_every_file(tmp_path):
    f = tmp_path / "held.jsonl"
    f.write_text('{"question": "What is the fee?"}\n{"question": "How old?"}\n')
    rec = tmp_path / "record.json"
    rec.write_text('{"kept": 1}')
    out = stamp_exclusions(rec, [f])
    assert out["kept"] == 1
    assert out["exclusion_files"] == {
        str(f): {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "questions": 2}
    }
    assert json.loads(rec.read_text()) == out

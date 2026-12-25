from citemind.generate.mix import cap, report
from citemind.generate.records import QA, QAType


def pairs(n, kind):
    return [QA(f"{kind.value}{i}", "q", "a", kind, [], 1) for i in range(n)]


def test_report_counts_by_type_and_the_share():
    r = report(pairs(80, QAType.DIRECT) + pairs(20, QAType.INDIRECT), pairs(25, QAType.DECLINE))
    assert r["answerable_by_type"] == {"direct": 80, "indirect": 20}
    assert r["decline_share"] == 0.2 and r["in_range"]


def test_report_says_how_many_declines_the_range_needs():
    r = report(pairs(100, QAType.DIRECT), pairs(5, QAType.DECLINE))
    assert r["declines_needed"] == [18, 25] and not r["in_range"]


def test_cap_keeps_every_entity_and_converging_pair_and_the_direct_indirect_ratio():
    allp = pairs(300, QAType.DIRECT) + pairs(100, QAType.INDIRECT) + pairs(10, QAType.ENTITY)
    for i, p in enumerate(allp):
        p.id = f"p{i}"
    out = cap(allp, 110)
    kinds = [p.type.value for p in out]
    assert kinds.count("entity") == 10
    assert kinds.count("direct") == 75 and kinds.count("indirect") == 25
    assert cap(allp, 10_000) == allp

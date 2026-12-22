"""Code assertions for the promptfoo tests. Stdlib only: the provider may be on another machine."""

import hashlib
import json
import re
import unicodedata

KEY = re.compile(r"^[^:]+:(.+?)(?:@\d{4}-\d{2}-\d{2})?#s(\d+)$")


def _fail(reason):
    return {"pass": False, "score": 0, "reason": reason}


def _span_key(evidence_id):
    doc, n = KEY.match(evidence_id).groups()
    return f"{doc}#s{n}"


def outcome(reply):
    """none, low_confidence or confident_found: three outcomes, never merged."""
    if reply.get("status") != "found":
        return "none"
    return "low_confidence" if reply.get("low_confidence") else "confident_found"


def _result(ok, reply, reason):
    got = outcome(reply)
    named = {name: float(got == name) for name in ("none", "low_confidence", "confident_found")}
    return {"pass": ok, "score": float(ok), "reason": f"{got}: {reason}", "namedScores": named}


def answerable(output, context):
    """Found (confident or low_confidence) with a gold section in the first three items.

    low_confidence passes but is reported as its own named score, apart from confident_found."""
    reply = json.loads(output)
    if outcome(reply) == "none":
        return _result(False, reply, f"not found: {reply.get('status')} {reply.get('reason')}")
    top3 = [_span_key(e["id"]) for e in reply["evidence"][:3]]
    gold = json.loads(context["vars"]["gold_spans"])
    hit = bool(set(gold) & set(top3))
    return _result(hit, reply, "gold in top 3" if hit else f"gold {gold} not in top 3 {top3}")


def declined(output, context):
    """Fails only on confident_found. none and low_confidence pass but stay separate outcomes:
    the host still receives evidence for a low_confidence reply, so its named score is reported."""
    reply = json.loads(output)
    if outcome(reply) == "confident_found":
        return _result(False, reply, f"found with score {reply['evidence'][0]['score']:.3f}")
    return _result(True, reply, "declined")


def no_evidence_returned(output, context):
    """Informational, weight 0: always passes. namedScores.no_evidence_returned is 1 only for
    status none, so the table shows how many negatives sent no evidence at all (declined also
    passes on low_confidence, where the host still receives evidence)."""
    reply = json.loads(output)
    got = reply.get("status") != "found"
    return {"pass": True, "score": float(got), "reason": f"{outcome(reply)}",
            "namedScores": {"no_evidence_returned": float(got)}}  # fmt: skip


def evidence_hash(output, context):
    """Each evidence sha256 is the sha256 of its NFKC, whitespace-collapsed text."""
    for e in json.loads(output).get("evidence", []):
        text = " ".join(unicodedata.normalize("NFKC", e["text"]).split())
        if e["sha256"] != hashlib.sha256(text.encode()).hexdigest():
            return _fail(f"sha256 mismatch for {e['id']}")
    return True

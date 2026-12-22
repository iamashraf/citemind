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


def answerable(output, context):
    """Found, and a gold section is among the first three evidence items."""
    reply = json.loads(output)
    if reply.get("status") != "found":
        return _fail(f"not found: {reply.get('status')} {reply.get('reason')}")
    top3 = [_span_key(e["id"]) for e in reply["evidence"][:3]]
    gold = json.loads(context["vars"]["gold_spans"])
    return bool(set(gold) & set(top3)) or _fail(f"gold {gold} not in top 3 {top3}")


def declined(output, context):
    """None, or found with low_confidence set. Found with high confidence fails."""
    reply = json.loads(output)
    if reply.get("status") == "none" or reply.get("low_confidence") is True:
        return True
    return _fail(f"found with high confidence: score {reply['evidence'][0]['score']:.3f}")


def evidence_hash(output, context):
    """Each evidence sha256 is the sha256 of its NFKC, whitespace-collapsed text."""
    for e in json.loads(output).get("evidence", []):
        text = " ".join(unicodedata.normalize("NFKC", e["text"]).split())
        if e["sha256"] != hashlib.sha256(text.encode()).hexdigest():
            return _fail(f"sha256 mismatch for {e['id']}")
    return True

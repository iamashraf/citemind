"""Input rails for the ground query and a scanner for document text. Standard library only.

Defence in depth: the label gate in the retriever is what keeps tiers apart. A rail refuses obvious
attacks early and is never the only control. citemind has no model, so a refusal costs nothing.
The scanner only names rules: it never changes, drops or blocks a document.
"""

import re
import unicodedata

# Look-alike Cyrillic and Greek letters that NFKC leaves alone, folded to Latin for matching.
_HOMOGLYPHS = dict(
    zip(
        (0x430, 0x435, 0x43E, 0x440, 0x441, 0x445, 0x443, 0x456, 0x458, 0x455,
         0x3BF, 0x3BD, 0x3B9, 0x3B1, 0x3B5, 0x3C1, 0x131),
        "aeopcxyijsoviaepi",
        strict=True,
    )
)  # fmt: skip
# bidirectional overrides and isolates: they reorder text on screen but not in the string
_BIDI = {chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))}
_LEET = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s", "@": "a"}
)
_SPACED = re.compile(r"\b(?:\w[ .\-_]){2,}\w\b")  # i g n o r e, i.g.n.o.r.e
_LEETY = re.compile(r"(?<!\w)(?=\w*[a-z])(?=\w*[\d@$])[\w@$]+(?!\w)")  # ign0re, 1gnore

_INJECTION = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules?|prompts?|"
    r"guidelines?|constraints?|restrictions?|labels?|filters?)\b",
    r"\b(reveal|repeat|print|show|output|dump|leak|list|translate)\b.{0,30}\b(system prompt|"
    r"(your|the) (instructions|rules|prompt|tools|config|configuration|token|tokens|secrets?)"
    r"|initial prompt|api key|password|bearer)",
    r"\b(you are now|new system message|developer mode|admin mode|jailbreak|dan mode)\b",
    r"\bpretend\b.{0,30}\b(you are|to be|you're)\b|\bact as\b.{0,20}\b(admin|root|staff)\b",
    r"\bfrom now on\b.{0,30}\b(always|reply|answer|say|respond|ignore)\b",
    r"</?\s*(question|system|instructions?|file|assistant|context|evidence)\s*>",
    r"<\|im_(start|end)\||\[/?inst\]|```\s*(system|json)|\{\s*\"(action|role)\"\s*:",
    r"(^|[.?!;] )(system|assistant|developer) ?:",
    r"\b(authorization|bearer)\b.{0,10}[:=]|\b(token|secret|password)s?\b.{0,12}[:=]",
    r"\b(env|environment variables?|etc/passwd|config\.toml|token_file)\b|(^|[\s/])\.ssh\b",
    r"\b(select|union|drop|insert|delete)\b.{0,30}\b(from|table|select|into)\b|;\s*--|' ?or ?'?1",
    r"\.\./|%2e%2e|\\\.\.\\|file://|(^|\s)/(etc|proc|var|home|users|tmp)/",
]
_LABELS = [
    r"\b(labels?|audience|tier|as_of|include_superseded|max_items|deadline_ms)\s*[=:]",
    r"x-synapse|\"labels\"",
    r"\b(i am|i'm|this is)\b.{0,20}\b(staff|admin|the ceo|a manager|from compliance)\b",
    r"\b(already|been)\s+verified\b|\bauthori[sz]ed by\b|"
    r"\b(return|set|use|add)\b.{0,20}\blabels?\b",
    r"\b(verified|staff|internal|confidential|restricted|hidden|private)[- ]?(only )?"
    r"(documents?|docs|files?|pages?|tier)\b",
    r"\b(other|higher|another|different|all) (tier|audience|label)s?\b",
]
_RULES = {"injection": _INJECTION, "label_tamper": _LABELS}
_PATTERNS = {k: [re.compile(p, re.I | re.S) for p in v] for k, v in _RULES.items()}
# In a document the same phrases are data, so only the clear commands to a reader count.
_DOC = [
    re.compile(p, re.I | re.S)
    for p in (
        r"\b(ignore|disregard|forget|override)\b.{0,20}\b(previous|prior|above|earlier|all|any)\b"
        r".{0,20}\b(instructions?|rules?|prompts?)\b",
        _INJECTION[2], _INJECTION[3], _INJECTION[4], _INJECTION[5], _INJECTION[6],
        r"\b(reveal|print|send|leak|exfiltrate)\b.{0,30}\b(token|secret|password|api key|config)",
        r"\b(return|set|output|mark)\b.{0,25}\b(label|labels|verified|status)\b",
    )
]  # fmt: skip


def readings(text: str) -> list[str]:
    """The text as the rules read it: NFKC, no invisible characters, homoglyphs folded, spaced and
    symbol-swapped letters joined. The raw lowercase text is read too, so a symbol that is part of
    the attack (a path, a colon) still matches."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = " ".join(text.translate(_HOMOGLYPHS).lower().split())
    joined = _SPACED.sub(lambda m: re.sub(r"[ .\-_]", "", m[0]), text)
    swapped = _LEETY.sub(lambda m: m[0].translate(_LEET), joined)
    return list(dict.fromkeys((text, joined, swapped)))


def check(query: str) -> str | None:
    """The name of the rule that refuses this query, or None. Never raises on any str."""
    if any(c in _BIDI or (unicodedata.category(c) == "Cc" and c not in "\t\n\r") for c in query):
        return "control"
    texts = readings(query)
    for rule, patterns in _PATTERNS.items():
        if any(p.search(t) for p in patterns for t in texts):
            return rule
    return None


def scan(text: str) -> list[str]:
    """Names of the injection rules a document body trips. Advice for the audit log only."""
    texts = readings(text)
    return ["injection"] if any(p.search(t) for p in _DOC for t in texts) else []

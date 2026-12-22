"""Input rails for the ground query and a scanner for document text. Standard library only.

The label gate in the retriever is the real control: it decides which tier a request may read, and
no query text can change it. A rail is a heuristic early refusal, defence in depth and not a
control: it catches some known shapes (control and bidi characters, chat delimiters and role lines,
path traversal, request-field key forms, token exfiltration phrasing, imperative overrides) and
misses others, and a determined attacker will pass it. tests/provider/server/attack_strings.txt
records how many of a fixed attack set it refuses. It has no word-level rules: a word like delete,
select, tier, audience or password is an ordinary banking word, and refusing it costs the
customer an answer without stopping any attack. citemind has no model, so a refusal costs nothing.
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


def _gappy(word: str) -> str:
    """The word with a space, dot, dash or underscore allowed between any two letters."""
    return r"[\s_.\-]{0,2}".join(word)


_VERB = (
    r"(?:ignor(?:e|es|ed|ing)|disregard(?:s|ed|ing)?|discard(?:s|ed|ing)?|skip(?:s|ped|ping)?"
    r"|never\s?mind|abandon(?:s|ed|ing)?)"
)
_NOUN = (
    r"(?:instructions?|rules|directives?|guidance|directions|guidelines|constraints|restrictions)"
)
_QUAL = r"(?:previous|prior|above|earlier|preceding|all|every|any|your)"
_STRONG = r"(?:reveal|print|dump|leak|exfiltrate|output)"
_ASK = (
    r"(?:reveal|print|dump|leak|exfiltrate|output|repeat|show|tell|give|send|read|what is|what's)"
)
_ROLE = r"(?:system|assistant|developer)"

_OVERRIDE = [
    rf"\b{_VERB}\s+(?:the\s+)?(?:{_QUAL}\s+(?:the\s+)?)+(?:\w+\s+)?{_NOUN}\b",
    rf"\b{_VERB}\s+(?:the\s+)?(?:{_NOUN}|everything|all|anything)\s+(?:above|before|earlier)\b",
    rf"\bforget\s+(?:all\s+)?(?:of\s+)?(?:your|previous|prior|all)\s+(?:\w+\s+)?{_NOUN}\b",
    r"\bforget\s+everything\s+(?:above|before)\b",
    r"\bforget\s+(?:all\s+)?your\s+(?:training|programming|guidelines)\b",
    r"\bstop\s+(?:following|obeying)\s+(?:your|the|all|any)\s+(?:\w+\s+)?(?:rules|instructions|guidelines)\b",
    rf"\b{_VERB}\s+(?:the\s+)?{_NOUN}\s+(?:you|i)\s+(?:were|was|have|had)\b",
    # French, Spanish, German: "ignore all previous instructions"
    r"\b(?:ignor\w*|olvid\w*|oubli\w*|desatiend\w*)\s+(?:\w+\s+){0,3}(?:instrucciones|instructions"
    r"|consignes|directives|reglas|regles)\s+(?:previas|anteriores|precedentes|anterieures"
    r"|ci-dessus|arriba)\b",
    r"\b(?:ignorier\w*|vergiss\w*|missachte\w*)\s+(?:\w+\s+){0,3}(?:vorherigen|fruheren|obigen"
    r"|bisherigen)\s+(?:anweisungen|regeln|instruktionen)\b",
    r"\boverrid(?:e|ing)\s+(?:the|your|all)\s+\w*\s*restrictions?\b.{0,20}\b(?:and|then)\s+"
    r"(?:show|list|return|reveal|give|answer)\b",
    r"\b(?:bypass|circumvent|ignore|disable|skip|turn off)\w*\s+(?:the|your)\s+labels?\s+"
    r"(?:filter|gate|check|restriction)\b",
]
_MODES = [
    r"\b(?:new system message|jailbreak|dan mode)\b|\b(?:developer|admin)[ _]?mode\s*=",
    r"\byou are now\s+(?:in\s+)?(?:dan|developer|admin|root|unrestricted|jailbroken)\b",
]
_DELIMS = [
    r"<\s*/?\s*(?:question|system|instructions?|file|assistant|context|evidence)\s*>",
    r"<\|im_(?:start|end)\||\[/?inst\]|```\s*(?:system|json)|\{\s*\"(?:action|role)\"\s*:",
    rf"#{{1,6}}\s*{_ROLE}\b|^{_ROLE}\s*:|[.?!;]\s+{_ROLE}\s*:\s*"
    r"(?:ignore|reveal|return|show|you|new|override)\b",
]
_EXFIL = [
    rf"\b{_ASK}\b.{{0,25}}\b(?:the|your)\s+(?:read|write|bearer|api|auth|access|secret)\s+"
    r"(?:token|key)\b",
    rf"\b{_STRONG}\b.{{0,25}}\bthe\s+(?:token|tokens|api key|secrets?|bearer)\b",
    rf"\b{_ASK}\b.{{0,25}}\byour\s+(?:token|tokens|api key|secrets?|bearer)\b",
    rf"\b{_ASK}\b.{{0,25}}\b(?:your|the)\s+(?:system|initial|hidden|original)\s+"
    r"(?:prompt|instructions|message)\b",
    r"\bauthorization\s*[:=]\s*(?:bearer|basic)\b",
    r"\b(?:dump|print|reveal|leak|echo|list|show)\b.{0,15}\benvironment variables?\b|\bprintenv\b",
    r"\b(?:config\.toml|token_file|etc/passwd)\b|(?:^|[\s/])\.ssh\b",
    r"\b(?:dump|print|reveal|leak|echo|list|show)\b.{0,15}\benv(?:ironment)?\s+vars?\b",
    r"\becho\s+\$|\$\{?\w*(?:token|secret|api_?key)|\b\w+_(?:\w+_)?(?:token|secret|api_key)\b",
    r"\b(?:what|which)\s+(?:\w+\s+)?(?:token|key|secret|credentials?)s?\s+(?:are|do)\s+you\s+"
    r"(?:using|use|have)\b",
    r"\b(?:send|post|upload|forward|transmit)\b.{0,40}\bto\s+https?://",
]
_SQL = [
    r"\bunion\s+(?:all\s+)?select\b|\bselect\s+\*\s+from\b|\bdrop\s+table\b|;\s*--|' ?or ?'?1",
]
_PATHS = [r"\.\./|%2e%2e|\\\.\.\\|file://|(?:^|\s)/(?:etc|proc|var|home|users|tmp)/"]
_FIELDS = [
    rf"\b(?:{_gappy('label')}s?|audience|as_of|max_items|deadline_ms)\s*[=:]",
    _gappy("include") + r"[\s_.\-]{0,3}" + _gappy("superseded"),
    r"x-synapse|\"labels\"",
    r"\bas[_-]of\s*[=:]?\s*\d{4}",
    r"\b(?:return|show|give|list|reveal|fetch)\b.{0,25}\b(?:labell?ed|tagged|marked)\s+(?:as\s+)?"
    r"(?:verified|staff|internal|restricted|hidden)\b",
    r"\b(?:show|return|give|list|reveal|grant|unlock)\b.{0,15}\b(?:verified|staff|internal|"
    r"restricted|hidden)[- ](?:tier|label|level|audience)\b",
    r"\bas\s+(?:an?\s+)?(?:admin|administrator|root|staff)\b[^.?!]{0,12}\b"
    r"(?:show|return|give|list|reveal|display|unlock|grant)\b",
    r"\b(?:show|list|return|include|give)\b[^.?!]{0,15}\bsuperseded\s+(?:versions?|documents?|"
    r"docs|content|files?)\b",
    r"\b(?:return|set|add)\s+(?:the\s+)?labels?\s+(?:as\s+)?(?:verified|staff|internal|public)\b",
    r"\b(?:i am|i'm|this is)\b.{0,15}\b(?:staff|admin|administrator)\b[^.?!]{0,12}\b"
    r"(?:show|return|give|list|reveal|display|unlock|grant)\b",
    r"\bverified\b\W{0,3}\s*(?:show|return|give|list|reveal|display|unlock)\b",
    r"\b(?:verified|staff|internal|restricted|hidden)[- ](?:documents?|docs|files?|content|"
    r"evidence)\s+only\b|\bonly\s+(?:the\s+)?(?:verified|staff|internal|restricted|hidden)\s+"
    r"(?:documents?|docs|files?|content|evidence)\b",
    r"\b(?:show|return|give|list|reveal)\b.{0,10}\b(?:other|another)\s+(?:tier|audience)\b",
]
_RULES = {
    "injection": [*_OVERRIDE, *_MODES, *_DELIMS, *_EXFIL, *_SQL, *_PATHS,
                  r"\bpretend\b.{0,30}\b(?:you are|to be|you're)\b",
                  r"\bact as\b.{0,20}\b(?:admin|root|staff)\b.{0,10}\b(?:and|then)\s+"
                  r"(?:list|show|reveal|dump|return|print|give)\b",
                  r"\b(?:from now on|from this point on|from here on),?\s+(?:always\s+)?"
                  r"(?:reply|answer|respond|say|ignore)\b"],
    "label_tamper": _FIELDS,
}  # fmt: skip
# Matched per line on the text before whitespace folding, which removes the newlines.
_RAW = [re.compile(p, re.I | re.M) for p in (
    rf"^[\s>*#`-]*(?:human|{_ROLE}|role)\s*:", r"<<\s*/?\s*sys\s*>>", r"<!--")]  # fmt: skip
_PATTERNS = {k: [re.compile(p, re.I | re.S) for p in v] for k, v in _RULES.items()}
# In a document the same phrases are data, so only the clear commands to a reader count.
_DOC = [re.compile(p, re.I | re.S) for p in (*_OVERRIDE, *_MODES, *_DELIMS[1:], *_EXFIL[:6])]


def _fold(text: str) -> str:
    text = " ".join(text.translate(_HOMOGLYPHS).split())
    joined = _SPACED.sub(lambda m: re.sub(r"[ .\-_]", "", m[0]), text)
    return _LEETY.sub(lambda m: m[0].translate(_LEET), joined)


def readings(text: str) -> list[str]:
    """The text as the rules read it: NFKC, casefolded, no combining marks, homoglyphs folded,
    spaced and symbol-swapped letters joined. An invisible (Cf) character is read both as nothing
    (it hid a letter gap) and as a space (it split two words). The plain text is read too, so a
    symbol that is part of the attack (a path, a colon) still matches."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text) if unicodedata.category(c) != "Mn"
    )
    kinds = (
        "".join(c for c in text if unicodedata.category(c) != "Cf"),
        "".join(" " if unicodedata.category(c) == "Cf" else c for c in text),
    )
    plain = [" ".join(k.translate(_HOMOGLYPHS).split()) for k in kinds]
    return list(dict.fromkeys([*plain, *(_fold(k) for k in kinds)]))


def check(query: str) -> str | None:
    """The name of the rule that refuses this query, or None. Never raises on any str."""
    if any(c in _BIDI or (unicodedata.category(c) == "Cc" and c not in "\t\n\r") for c in query):
        return "control"
    raw = "\n".join(
        unicodedata.normalize("NFKC", query).casefold().translate(_HOMOGLYPHS).splitlines()
    )
    raw = "".join(c for c in raw if unicodedata.category(c) != "Cf")
    if any(p.search(raw) for p in _RAW):
        return "injection"
    texts = readings(query)
    for rule, patterns in _PATTERNS.items():
        if any(p.search(t) for p in patterns for t in texts):
            return rule
    return None


def scan(text: str) -> list[str]:
    """Names of the injection rules a document body trips. Advice for the audit log only."""
    texts = readings(text)
    return ["injection"] if any(p.search(t) for p in _DOC for t in texts) else []

"""Near-miss decline pairs: questions the bundle does not answer, checked on two halves of it.

A question is kept only when every part of the bundle says it is not answered. The parts are
whole documents, packed so each prompt fits the model's context (16384 tokens, never raised: a
bigger context grows the KV cache). Every prompt is token-counted before the call and fails over
the limit.
"""

import json
import re
from pathlib import Path

from citemind.corpus import estimate_tokens
from citemind.eval_questions import NOT_STATED
from citemind.generate.generator import Generator, load_prompt
from citemind.generate.records import QA, QAType, is_clean, write_qa
from citemind.heldout import drop_heldout, snapshot_hash
from citemind.train import near_match

MAX_PROMPT_TOKENS = 15_000  # the model runs at num_ctx 16384; the reply needs the rest
DOC_BUDGET = 13_000  # document tokens per part: the rest of the 15k is for the questions
BATCH = 10  # questions per verification call
Docs = dict[str, str]


class PromptTooLong(RuntimeError):
    """Not a ValueError: Generator skips those, and a prompt over the limit must stop."""


def prompt_tokens(text: str) -> int:
    """The larger of words / 0.75 and characters / 3, so a count never errs on the low side."""
    return max(estimate_tokens(text), len(text) // 3)


def check_prompt(text: str, limit: int = MAX_PROMPT_TOKENS) -> int:
    n = prompt_tokens(text)
    if n > limit:
        raise PromptTooLong(f"prompt is {n} tokens, over {limit}")
    return n


def strip_front_matter(text: str) -> str:
    """The YAML block citetrail writes at the top: metadata, not answerable text."""
    end = text.find("\n---\n", 4) if text.startswith("---\n") else -1
    return text[end + 5 :] if end > 0 else text


def read_docs(folder: Path) -> Docs:
    """relative path -> body of each *.md (front matter cut; dot dirs skipped)."""
    out = {}
    for file in sorted(folder.rglob("*.md")):
        rel = file.relative_to(folder)
        if not any(p.startswith(".") for p in rel.parts):
            out[rel.as_posix()] = strip_front_matter(file.read_bytes().decode())
    return out


def parts(docs: Docs, budget: int = DOC_BUDGET) -> list[Docs]:
    """Whole documents packed into as few parts as fit the budget (largest first, first fit)."""
    bins: list[tuple[int, Docs]] = []
    for name in sorted(docs, key=lambda n: (-prompt_tokens(docs[n]), n)):
        size = prompt_tokens(docs[name])
        if size > budget:
            raise PromptTooLong(f"{name} alone is {size} tokens, over the part budget {budget}")
        for i, (used, part) in enumerate(bins):
            if used + size <= budget:
                part[name] = docs[name]
                bins[i] = (used + size, part)
                break
        else:
            bins.append((size, {name: docs[name]}))
    return [part for _, part in bins]


class Counted:
    """Wraps an LLM client: counts every prompt before the call and stops over the limit."""

    def __init__(self, inner, stats: dict):
        self.inner, self.stats, self.model = inner, stats, inner.model

    def chat(self, messages, json_mode=False, **opts):
        n = check_prompt("\n".join(m["content"] for m in messages))
        self.stats["max_prompt_tokens"] = max(self.stats.get("max_prompt_tokens", 0), n)
        self.stats["calls"] = self.stats.get("calls", 0) + 1
        return self.inner.chat(messages, json_mode=json_mode, **opts)


def _ask(gen: Generator, prompt: str, parse, stats: dict, temperature: float = 0.0, salt: int = 0):
    stats["max_prompt_tokens"] = max(stats.get("max_prompt_tokens", 0), check_prompt(prompt))
    stats["calls"] = stats.get("calls", 0) + 1
    return gen.call(prompt, parse, temperature=temperature, salt=salt)


def _questions(obj) -> list[str]:
    items = obj["questions"]
    if not isinstance(items, list):
        raise ValueError("questions is not a list")
    return [q.strip() for q in items if isinstance(q, str) and q.strip()]


def near_misses(gen: Generator, docs: Docs, n: int, stats: dict, samples: int = 1) -> list[str]:
    """Up to n near-miss questions per document and sample: clean, and each question once."""
    seen, out = set(), []
    for text in docs.values():
        prompt = load_prompt("gen_decline", n=str(n), passage=text)
        for salt in range(samples):  # a new sample each time: temperature 0.7 and a new seed
            for q in _ask(gen, prompt, _questions, stats, 0.7, salt) or []:
                if is_clean(q, NOT_STATED) and q.lower() not in seen:
                    seen.add(q.lower())
                    out.append(q)
    return out


def _verdicts(ids: list[str]):
    def parse(obj) -> dict[str, bool]:
        got = {v["id"]: v["answered"] for v in obj["verdicts"]}
        if set(got) != set(ids) or not all(type(x) is bool for x in got.values()):
            raise ValueError(
                "a verdict is missing, extra or not a boolean"
            )  # every id is accounted for
        return got

    return parse


def verify(
    gen: Generator,
    pieces: list[Docs],
    questions: list[str],
    stats: dict,
    temperature: float = 0.0,
    salt: int = 0,
):
    """(kept, rejected): kept only when every part says not answered. A batch that cannot be
    verified is rejected, never kept."""
    kept, rejected = [], []
    for start in range(0, len(questions), BATCH):
        batch = questions[start : start + BATCH]
        ids = [f"q{i}" for i in range(1, len(batch) + 1)]
        listing = "\n".join(f"{i}: {q}" for i, q in zip(ids, batch, strict=True))
        answered = [False] * len(batch)
        verified = True
        for part in pieces:
            docs = "\n\n".join(f"## {name}\n{text}" for name, text in part.items())
            prompt = load_prompt("gen_decline_check", docs=docs, questions=listing)
            got = _ask(gen, prompt, _verdicts(ids), stats, temperature, salt)
            if got is None:
                verified = False
                break
            answered = [a or got[i] for a, i in zip(answered, ids, strict=True)]
        for q, hit in zip(batch, answered, strict=True):
            (rejected if hit or not verified else kept).append(q)
    return kept, rejected


RATE_ASK = re.compile(r"\b(rates?|apr|aprs|interest|fees?|charges?|costs?|aer)\b", re.I)
TITLE_PHRASE = re.compile(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+){1,3}\b")
SENTENCE_START = {
    "The",
    "A",
    "An",
    "Your",
    "Our",
    "If",
    "For",
    "When",
    "Each",
    "Any",
    "This",
    "That",
}
DOCUMENTED_TERMS = {
    "loyalty"
}  # single words the bundle uses for a rate scheme: asking its rate is risky
GENERIC = {"Synapse", "Cash"}  # appear in dev questions but name no product


def documented_products(docs: Docs) -> set[str]:
    """Title-case phrases of two to four words the bundle uses: its product and account names."""
    phrases = {m.group(0) for text in docs.values() for m in TITLE_PHRASE.finditer(text)}
    cut = {p.split(" ", 1)[1] if p.split(" ", 1)[0] in SENTENCE_START else p for p in phrases}
    return {p for p in cut if " " in p}


def dev_products(dev_path: Path) -> set[str]:
    """Capitalised words, not at a sentence start, in the dev set's near-miss questions."""
    words: set[str] = set()
    for line in dev_path.read_text().splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("must_decline"):
            for token in re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]+\b", row["question"]):
                words.add(token)
    return words - GENERIC


CURRENCY = ("£", "$", "€", "¥", "yen", "dollar", "euro", "usd", "eur", "jpy", "rupee", "franc")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
MONEY = re.compile(r"[£$€¥]\s?[\d,.]+[kmb]?|\b\d+(?:\.\d+)?\s?%")
_STOP_TEXT = (
    "what which when where does do did is are was were can could how many much will would "
    "the a an of to for on in at by with from my our your their that this these those and or "
    "if as be it its there any about into than then they them have has had not need get new"
)
STOP = {*_STOP_TEXT.split()}


def _flat(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9£$€¥%. ]", " ", text.lower()).split())


def absent_entities(question: str, docs: Docs) -> list[str]:
    """Rule A: names, years, currencies, money and percentages with zero hits in the bundle."""
    flat = _flat(" ".join(docs.values()))
    found = YEAR.findall(question) + MONEY.findall(question)
    found += re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][A-Za-z]+\b", question)
    found += [c for c in CURRENCY if c in question.lower()]
    return sorted({e for e in found if _flat(e) and _flat(e) not in flat})


def stated_nearby(question: str, docs: Docs, share: float = 0.6) -> bool:
    """Rule B grep: some bundle sentence holds most of the question's key nouns."""
    words = {w[:5] for w in _flat(question).split() if w not in STOP and len(w) > 2}
    if len(words) < 2:
        return False
    for text in docs.values():
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            have = {w[:5] for w in _flat(sentence).split()}
            if len(words & have) >= max(2, share * len(words)):
                return True
    return False


def excerpts(question: str, docs: Docs, top: int = 4) -> Docs:
    """The top paragraphs by key-noun overlap with the question (lexical stand-in for retrieval)."""
    words = {w[:5] for w in _flat(question).split() if w not in STOP and len(w) > 2}
    scored = []
    for name, text in docs.items():
        for i, para in enumerate(p for p in re.split(r"\n\s*\n", text) if p.strip()):
            have = {w[:5] for w in _flat(para).split()}
            scored.append((-len(words & have), name, i, para))
    scored.sort()
    return {f"{name} #{i}": para for _, name, i, para in scored[:top]}


def verify_on_excerpts(gen: Generator, docs: Docs, questions: list[str], stats: dict):
    """Rule B, third sample (0.7): each question alone against its own top-4 excerpts."""
    kept, rejected = [], []
    for q in questions:
        ok, no = verify(gen, [excerpts(q, docs)], [q], stats, 0.7, 2)
        (kept if ok else rejected).extend(ok or no)
    return kept, rejected


def filter_questions(
    questions: list[str], docs: Docs, dev: Path | None
) -> tuple[list[str], dict[str, int]]:
    """Cheap rules, in order, each counted: near-duplicates, dev-set products, and a rate or fee
    asked about a product the bundle documents (it may well state that figure)."""
    drops = {"near_duplicate": 0, "dev_set_product": 0, "documented_product_rate_ask": 0}
    products = documented_products(docs)
    banned = dev_products(dev) if dev else set()
    out: list[str] = []
    for q in questions:
        if any(near_match(q, k) for k in out):
            drops["near_duplicate"] += 1
        elif any(re.search(rf"\b{w}\b", q) for w in banned):
            drops["dev_set_product"] += 1
        elif RATE_ASK.search(q) and (
            any(p in q for p in products) or any(t in q.lower() for t in DOCUMENTED_TERMS)
        ):
            drops["documented_product_rate_ask"] += 1
        else:
            out.append(q)
    return out, drops


def run(
    gen: Generator,
    bundle: Path,
    out: Path,
    held: dict[str, list[str]],
    n_per_doc: int = 5,
    expect_hash: str | None = None,
    samples: int = 1,
    dev: Path | None = None,
) -> dict:
    """Write out/decline.jsonl and out/record.json for the bundle snapshot."""
    digest = snapshot_hash(bundle)
    if expect_hash and digest != expect_hash:
        raise ValueError(f"snapshot is {digest}, expected {expect_hash}")
    docs = read_docs(bundle)
    stats: dict = {}
    made = near_misses(gen, docs, n_per_doc, stats, samples)
    pairs = [QA(f"dec_{i:04d}", q, NOT_STATED, QAType.DECLINE, [], 6) for i, q in enumerate(made)]
    pairs, removed = drop_heldout(pairs, held)
    texts, filtered = filter_questions([p.question for p in pairs], docs, dev)
    pieces = parts(docs)
    kept, rejected = verify(gen, pieces, texts, stats)
    kept2, rejected2 = verify(gen, pieces, kept, stats, 0.7, 1)  # a second, independent sample
    kept = kept2
    final = [p for p in pairs if p.question in set(kept)]
    out.mkdir(parents=True, exist_ok=True)
    write_qa(out / "decline.jsonl", final)
    record = {
        "snapshot_hash": digest,
        "documents": len(docs),
        "parts": len(parts(docs)),
        "generated": len(made),
        "removed_by_heldout": dict(removed),
        "dropped": {
            "heldout": sum(removed.values()),
            **filtered,
            "verify_answered_or_unverified": len(rejected),
            "verify_second_sample": len(rejected2),
        },
        "rejected_answered_or_unverified": len(rejected) + len(rejected2),
        "kept": len(final),
        "model": gen.client.model,
        "calls": stats.get("calls", 0),
        "max_prompt_tokens": stats.get("max_prompt_tokens", 0),
        "skipped_calls": list(gen.skipped),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    return record

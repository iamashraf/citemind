"""Turn a folder of Markdown documents into chunks that keep their document name."""

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"'])\s+")
INDEX_FILES = {"README.md"}  # folder indexes list the documents, they hold no content

WORDS_PER_TOKEN = 0.75  # shortcut: no real tokenizer, so tokens ~ words / 0.75


@dataclass
class Chunk:
    chunk_id: str
    chapter: str
    position: int
    text: str


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.split()) / WORDS_PER_TOKEN)


def version_line(raw: str) -> str:
    """The front matter facts that tell two versions of a document apart, as one sentence."""
    match = FRONT_MATTER.match(raw)
    meta = yaml.safe_load(match.group(1)) if match else None
    if not isinstance(meta, dict):
        return ""
    parts = []
    if meta.get("effective_date"):
        parts.append(f"Effective from {meta['effective_date']}.")
    if meta.get("superseded_by"):
        parts.append(f"Superseded by the document {meta['superseded_by']}.")
    return " ".join(parts)


def paragraphs_of(raw: str) -> list[str]:
    """Drop the YAML front matter; return whitespace-normalized paragraphs."""
    text = FRONT_MATTER.sub("", raw.replace("\r\n", "\n"), count=1)
    return [p for p in (" ".join(p.split()) for p in re.split(r"\n\s*\n", text)) if p]


def chunk_paragraphs(paragraphs: list[str], size: int, overlap: int) -> list[str]:
    """Pack paragraphs into ~size-token chunks; each chunk repeats up to `overlap` tokens
    of whole paragraphs from the end of the previous one. A paragraph is never split."""
    chunks: list[str] = []
    current: list[str] = []
    tokens = 0
    fresh = False  # current holds a paragraph not yet emitted
    for para in paragraphs:
        n = estimate_tokens(para)
        if current and fresh and tokens + n > size:
            chunks.append("\n\n".join(current))
            current = _tail(current, overlap)
            tokens = sum(map(estimate_tokens, current))
            fresh = False
        current.append(para)
        tokens += n
        fresh = True
    if fresh:
        chunks.append("\n\n".join(current))
    return chunks


def _tail(paragraphs: list[str], budget: int) -> list[str]:
    tail: list[str] = []
    remaining = budget
    for para in reversed(paragraphs):
        remaining -= estimate_tokens(para)
        if remaining < 0:
            break
        tail.insert(0, para)
    return tail or _trailing_sentences(paragraphs[-1], budget)


def _trailing_sentences(paragraph: str, budget: int) -> list[str]:
    """Last whole sentences of `paragraph` that fit `budget`, as one paragraph."""
    picked: list[str] = []
    for sentence in reversed(SENTENCE_END.split(paragraph)):
        budget -= estimate_tokens(sentence)
        if budget < 0:
            break
        picked.insert(0, sentence)
    return [" ".join(picked)] if picked else []


def build_chunks(folder: Path, size: int, overlap: int) -> list[Chunk]:
    """Chunk every .md file in `folder`, in name order. `chapter` holds the document name."""
    chunks: list[Chunk] = []
    for path in sorted(folder.rglob("*.md")):
        if path.name in INDEX_FILES:
            continue
        raw = path.read_text()
        paragraphs = paragraphs_of(raw)
        if version := version_line(raw):
            paragraphs.insert(1, version)  # right under the title
        for text in chunk_paragraphs(paragraphs, size, overlap):
            n = len(chunks)
            chunks.append(Chunk(f"c_{n + 1:04d}", path.stem, n, text))
    return chunks


def write_chunks(chunks: list[Chunk], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(asdict(c)) + "\n" for c in chunks))


def read_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text().splitlines() if line]

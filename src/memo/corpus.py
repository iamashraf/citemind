"""Turn a Project Gutenberg text file into chapter-aware chunks."""

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

END_MARKER = re.compile(r"^\*\*\* END OF .*$", re.MULTILINE)
CHAPTER_HEADING = re.compile(r"^CHAPTER [IVXLCDM]+\.?$")
BRACKET_NOTE = re.compile(r"\[(?:Illustration|Transcriber)[^\]]*\]", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"'])\s+")
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})

WORDS_PER_TOKEN = 0.75  # shortcut: no real tokenizer, so tokens ~ words / 0.75


@dataclass
class Chunk:
    chunk_id: str
    chapter: str
    position: int
    text: str


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.split()) / WORDS_PER_TOKEN)


def clean(raw: str) -> list[str]:
    """Drop archive header, footer and front matter; return normalized paragraphs."""
    text = raw.replace("\r\n", "\n").translate(QUOTES).replace("™", "")
    if match := END_MARKER.search(text):
        text = text[: match.start()]
    text = BRACKET_NOTE.sub("", text)
    text = re.sub(r"_([^_\n]+(?:\n[^_\n]+)*)_", r"\1", text)  # Gutenberg italics
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if p]
    start = next(i for i, p in enumerate(paragraphs) if CHAPTER_HEADING.match(p))
    paragraphs = paragraphs[start:]
    if paragraphs[-1].rstrip(".") == "THE END":
        paragraphs.pop()
    return paragraphs


def split_chapters(paragraphs: list[str]) -> list[tuple[str, list[str]]]:
    """Group paragraphs under 'CHAPTER I. TITLE' labels; the title line is the heading's."""
    chapters: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(paragraphs):
        if CHAPTER_HEADING.match(paragraphs[i]):
            label = paragraphs[i]
            if i + 1 < len(paragraphs) and paragraphs[i + 1].isupper():
                i += 1
                label = f"{label} {paragraphs[i]}"
            chapters.append((label, []))
        else:
            chapters[-1][1].append(paragraphs[i])
        i += 1
    return chapters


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


def build_chunks(raw: str, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for label, paragraphs in split_chapters(clean(raw)):
        for text in chunk_paragraphs(paragraphs, size, overlap):
            n = len(chunks)
            chunks.append(Chunk(f"c_{n + 1:04d}", label, n, text))
    return chunks


def write_chunks(chunks: list[Chunk], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(asdict(c)) + "\n" for c in chunks))


def read_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text().splitlines() if line]

"""The paragraphs, list items and table rows of a section: what is embedded besides the section.

A sub-span only adds a vector. Evidence is always the whole section, so ids and text never change.
The sub-span text is fixed by these rules, because it is hashed into the vector cache keys:

- The heading line is dropped. Blocks are separated by blank lines.
- A paragraph is its lines joined by one space.
- A list item starts at "-", "*", "+", "1." or "1)". Indented lines after it belong to it.
  The marker is dropped.
- A fenced code block is one sub-span, without its fences and blank lines.
- A table row becomes "<first cell>: <header> <cell>; ...". The headers come from a first row
  that is followed by a separator row ("|---|"). With no header, the cells are joined bare.
  Empty cells are skipped.
- A section that is one paragraph, one list item or one code block gets no sub-span. A table does.
"""

import re

# the embedding scheme: a section scores the max of its own vector and its best sub-span
SCHEME = "subspans-max-v1"

_HEADING = re.compile(r"#{1,3} +\S")
_FENCE = re.compile(r"```|~~~")
_ITEM = re.compile(r"(?:[-*+]|\d+[.)])\s+")
_SEPARATOR = re.compile(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _row(cells: list[str], header: list[str] | None) -> str:
    named = [
        f"{h} {c}" if h and header else c
        for i, c in enumerate(cells[1:], 1)
        if c
        for h in [header[i] if header and i < len(header) else ""]
    ]
    return f"{cells[0]}: {'; '.join(named)}" if named else cells[0]


def _table(lines: list[str]) -> list[str]:
    header = None
    if len(lines) > 1 and _SEPARATOR.fullmatch(lines[1].strip()):
        header, lines = _cells(lines[0]), lines[2:]
    return [_row(c, header) for c in map(_cells, lines) if any(c)]


def _blocks(lines: list[str]) -> list[tuple[str, list[str]]]:
    """(kind, lines) per block, kind being text, item, code or table."""
    blocks: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    fenced = False
    for line in lines:
        text = line.strip()
        if _FENCE.match(text):
            fenced = not fenced
            if fenced:
                current = ("code", [])
                blocks.append(current)
            continue
        if fenced:
            if text:
                current[1].append(text)  # type: ignore[index]
        elif not text:
            current = None
        elif text.startswith("|"):
            if current is None or current[0] != "table":
                current = ("table", [])
                blocks.append(current)
            current[1].append(text)
        elif _ITEM.match(text):
            current = ("item", [_ITEM.sub("", text, count=1)])
            blocks.append(current)
        elif current is None or current[0] == "table":
            current = ("text", [text])
            blocks.append(current)
        else:
            current[1].append(text)
    return blocks


def sub_texts(text: str) -> tuple[str, ...]:
    """The sub-span texts of one section's text, in document order."""
    lines = text.splitlines()
    if lines and _HEADING.match(lines[0]):
        lines = lines[1:]
    blocks = [b for b in _blocks(lines) if b[1]]
    if len(blocks) == 1 and blocks[0][0] != "table":
        return ()
    out: list[str] = []
    for kind, block in blocks:
        out += _table(block) if kind == "table" else [" ".join(block)]
    return tuple(out)

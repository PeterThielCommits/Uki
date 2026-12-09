"""Build text + structure blocks from logical lines (shared by TXT/MD/PDF/DOCX parsers)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import dropwhile

from uki.core.types import Block, BlockKind

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_MD_LIST = re.compile(r"^(?:[-*•]|\d{1,3}[.)])\s+\S")


@dataclass(frozen=True)
class Line:
    text: str
    kind: BlockKind | None  # None = blank separator
    level: int | None = None


def assemble(lines: list[Line]) -> tuple[str, tuple[Block, ...]]:
    """Join logical lines; block offsets index the returned text. Leading empty lines are dropped *before* the
    offsets are counted: stripping them afterwards would shift every block by the removed newlines."""
    lines = list(dropwhile(lambda ln: not ln.text, lines))
    parts: list[str] = []
    blocks: list[Block] = []
    pos = 0
    for line in lines:
        if parts:
            parts.append("\n")
            pos += 1
        parts.append(line.text)
        if line.kind is not None and line.text:
            blocks.append(Block(kind=line.kind, start=pos, end=pos + len(line.text), level=line.level))
        pos += len(line.text)
    return "".join(parts).strip("\n"), tuple(blocks)


def markdown_lines(text: str) -> list[Line]:
    out: list[Line] = []
    for raw in text.split("\n"):
        line = raw.strip()
        heading = _MD_HEADING.match(line)
        if not line:
            out.append(Line("", None))
        elif heading:
            out.append(Line(heading.group(2).strip(), "heading", len(heading.group(1))))
        elif _MD_LIST.match(line):
            out.append(Line(line, "list_item"))
        else:
            out.append(Line(line, "paragraph"))
    while out and out[0].kind is None:
        out.pop(0)
    return out

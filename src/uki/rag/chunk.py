"""Structure-aware chunking with exact source offsets (citations need `record.text[start:end] == chunk.text`).

Token count is approximated by whitespace words; windows prefer to end at a line break.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from uki.core.types import Record

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    id: str
    record_id: str
    start: int
    end: int
    text: str
    lang: str


def _cut(spans: list[tuple[int, int]], text: str, i: int, max_tokens: int) -> int:
    """Exclusive end index of the window starting at word i, snapped back to a line break if one is near."""
    j = min(len(spans), i + max_tokens)
    if j == len(spans):
        return j
    floor = i + max(1, int(max_tokens * 0.7))
    for k in range(j, floor, -1):
        if "\n" in text[spans[k - 1][1] : spans[k][0]]:
            return k
    return j


def chunk_record(record: Record, max_tokens: int = 300, overlap: float = 0.15) -> list[Chunk]:
    if max_tokens < 1 or not 0 <= overlap < 1:
        raise ValueError("max_tokens >= 1 and 0 <= overlap < 1")
    text = record.text
    spans = [m.span() for m in _WORD.finditer(text)]
    out: list[Chunk] = []
    i = 0
    while i < len(spans):
        j = _cut(spans, text, i, max_tokens)
        start, end = spans[i][0], spans[j - 1][1]
        cid = hashlib.sha256(f"{record.id}:{start}:{end}".encode()).hexdigest()[:16]
        out.append(Chunk(f"chk_{cid}", record.id, start, end, text[start:end], record.lang.primary))
        if j == len(spans):
            break
        i = max(i + 1, j - int((j - i) * overlap))  # overlap of the actual (possibly snapped) window
    return out

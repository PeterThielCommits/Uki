"""[LAB] Open-licence Kazakh text for continued LoRA pre-training: cleaning, quality filter, leak barrier (ADR-0037).

No torch, so it is unit-testable. A document is kept only if it is Kazakh Cyrillic prose that the night's PII gate does
not stop on, and it shares no word 6-gram with any text the evaluation reads (`ShingleIndex`): web pages quote Wikipedia
and Abai, so a source that is "not the eval set" can still carry its sentences.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from uki.pii.detect import detect_spans

KK_SPECIAL = frozenset("әғқңөұүһӘҒҚҢӨҰҮҺ")  # i/І is shared with Ukrainian and Belarusian: not counted
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_CYR = re.compile(r"[Ѐ-ӿ]")
_LATIN = re.compile(r"[A-Za-z]")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_SENT_END = re.compile(r"(?<=[.!?…»”])\s+")
_MARKUP_LINE = re.compile(r"^\s*(?:\||\{\||\|\}|={2,}|\*\s*$|File:|Image:|Санат:|Category:)")
_SHINGLE_N = 6


def clean_text(text: str) -> str:
    """NFC, no control characters, wiki/table markup lines dropped, URLs removed, blank runs collapsed."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c)[0] != "C")
    lines = []
    for line in text.split("\n"):
        if _MARKUP_LINE.match(line):
            continue
        lines.append(re.sub(r"[ \t]+", " ", _URL.sub("", line)).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


@dataclass(frozen=True)
class Quality:
    min_chars: int = 400
    max_chars: int = 20_000
    min_cyr_share: float = 0.92  # Cyrillic among Cyrillic + Latin letters
    min_kk_special: float = 0.025  # Kazakh-only letters per letter: Kazakh prose ~0.08-0.12, Russian ~0
    max_digit_share: float = 0.08
    min_unique_lines: float = 0.7
    max_word_len: int = 40
    min_word_len_avg: float = 3.0
    max_avg_word_len: float = 9.5


def reject_reason(text: str, q: Quality = Quality()) -> str | None:
    """None if `text` (already cleaned) is usable Kazakh prose, else a short reason code (counted in the manifest)."""
    n = len(text)
    if n < q.min_chars:
        return "too_short"
    if n > q.max_chars:
        return "too_long"
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "no_letters"
    cyr, lat = len(_CYR.findall(text)), len(_LATIN.findall(text))
    if cyr / max(cyr + lat, 1) < q.min_cyr_share:
        return "not_cyrillic"
    if sum(c in KK_SPECIAL for c in letters) / len(letters) < q.min_kk_special:
        return "not_kazakh"
    if sum(c.isdigit() for c in text) / n > q.max_digit_share:
        return "digits"
    lines = [x for x in text.split("\n") if x.strip()]
    if len(lines) >= 4 and len(set(lines)) / len(lines) < q.min_unique_lines:
        return "repeated_lines"
    words = _WORD.findall(text)
    if not words or max(map(len, words)) > q.max_word_len:
        return "long_word"
    avg = sum(map(len, words)) / len(words)
    if not q.min_word_len_avg <= avg <= q.max_avg_word_len:
        return "word_length"
    top = Counter(w.lower() for w in words).most_common(1)[0][1]
    if len(words) >= 50 and top / len(words) > 0.15:
        return "repetitive"
    if detect_spans(text):
        return "pii"  # the night's PII gate would stop on it: public pages carry phones and e-mails
    return None


def passages(text: str, max_chars: int, min_chars: int = 200) -> list[str]:
    """Greedy chunks of whole sentences, each at most `max_chars` (an over-long sentence is cut at a space)."""
    out: list[str] = []
    cur = ""
    for sent in (s for para in text.split("\n") for s in _SENT_END.split(para) if s.strip()):
        while len(sent) > max_chars:
            cut = sent.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            piece, sent = sent[:cut], sent[cut:].lstrip()
            if cur:
                out.append(cur)
                cur = ""
            out.append(piece)
        if cur and len(cur) + 1 + len(sent) > max_chars:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return [p for p in out if len(p) >= min_chars]


def _shingles(text: str, n: int = _SHINGLE_N) -> Iterable[bytes]:
    words = [w.lower() for w in _WORD.findall(text)]
    for i in range(len(words) - n + 1):
        yield hashlib.blake2b(" ".join(words[i : i + n]).encode(), digest_size=8).digest()


class ShingleIndex:
    """Word 6-grams of everything the evaluation reads; `hits(text)` counts how many of a text's 6-grams are in it."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()
        self.texts = 0

    def add(self, text: str) -> None:
        self._seen.update(_shingles(text))
        self.texts += 1

    def __len__(self) -> int:
        return len(self._seen)

    def hits(self, text: str) -> int:
        return sum(1 for s in _shingles(text) if s in self._seen)


def doc_hash(text: str) -> str:
    return hashlib.blake2b(" ".join(text.lower().split()).encode(), digest_size=12).hexdigest()


def abai_split(poems: list[str], seed: int, test_share: float = 0.3) -> tuple[list[str], list[str]]:
    """Poem-level split: no poem is on both sides. Deterministic in (poems, seed)."""
    order = sorted(
        range(len(poems)), key=lambda i: hashlib.blake2b(f"{seed}:{poems[i]}".encode(), digest_size=8).digest()
    )
    n_test = max(1, round(len(poems) * test_share))
    test = {i for i in order[:n_test]}
    return [p for i, p in enumerate(poems) if i not in test], [p for i, p in enumerate(poems) if i in test]

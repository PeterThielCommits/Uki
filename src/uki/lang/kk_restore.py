"""Restore Kazakh letters in text typed without them, learned from the user's own Kazakh texts (ADR-0034).

On a Russian keyboard ә ғ қ ң ө ұ ү һ і become а г к н о у у х и/ы (ADR-0033), and keyboard translit read back into
Cyrillic (`informal_latn_to_cyrl`) loses them too. BM25 does not care: the index folds them away. A multilingual
embedder does: "узиндиге" is a different token sequence from "үзіндіге". The restorer is trained on the texts already in
the index, so it needs no external data and knows the user's own names and vocabulary:

1. word dictionary: folded form → the most frequent spelling in the corpus (both і → ы and і → и folds);
2. for a word the corpus never saw, a character n-gram model (stupid backoff, Brants et al., 2007) chooses, letter by
   letter in a beam, between the plain and the Kazakh letter. Kazakh vowel harmony makes the endings of an unseen form
   predictable from its root, which is why this generalises to inflections the dictionary misses.

Only words without Kazakh letters are touched, so correctly typed Kazakh passes through unchanged. Deterministic.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from uki.lang.kk_keyboard import kazakh_words

KK_LETTERS = frozenset("әғқңөұүһі")
_FOLD_Y = str.maketrans("әғқңөұүһі", "агкноуухы")
_FOLD_I = str.maketrans("әғқңөұүһі", "агкноуухи")
_ALT = {"а": "аә", "г": "гғ", "к": "кқ", "н": "нң", "о": "оө", "у": "уұү", "х": "хһ", "ы": "ыі", "и": "иі"}
# translit read back: Latin i and y stand for и, і, й and ы, so those four are one letter class; the rest as above
_FOLD_T = str.maketrans("әғқңөұүһіыйи", "агкноуухииии")
_ALT_T = _ALT | {"и": "иійы", "ы": "ыіий", "й": "йиіы"}
_WORD = re.compile(r"[а-яёәғқңөұүһіА-ЯЁӘҒҚҢӨҰҮҺІ]+")
_CYR = re.compile(r"[а-яёәғқңөұүһі]")
_BACKOFF = math.log(0.4)
_ALPHABET = 42
ORDER, BEAM = 5, 8
GATE_WORDS, GATE_SHARE = 2, 0.25  # corpus evidence that keyboard text is Kazakh (dev-tuned, ADR-0034)
_MAX_WORD = 40


def _is_kazakh(text: str, min_share: float) -> bool:
    low = text.lower()
    cyr = len(_CYR.findall(low))
    return cyr > 0 and sum(c in KK_LETTERS for c in low) / cyr >= min_share


@dataclass(frozen=True)
class KkRestorer:
    words: dict[str, str] = field(default_factory=dict)
    words_translit: dict[str, str] = field(default_factory=dict)
    ngrams: dict[str, int] = field(default_factory=dict)
    order: int = ORDER

    @classmethod
    def from_texts(cls, texts: Iterable[str], order: int = ORDER, min_kk_share: float = 0.01) -> KkRestorer:
        """Learn from the Kazakh texts among `texts` (Kazakh letters ≥ `min_kk_share` of Cyrillic letters) plus the
        built-in list of frequent Kazakh words, so a near-empty index still restores everyday words."""
        if not 2 <= order <= 8:
            raise ValueError("order must be in [2, 8]")
        counts: Counter[str] = Counter(w for w in kazakh_words() if len(w) <= _MAX_WORD)
        for t in texts:
            if _is_kazakh(t, min_kk_share):
                counts.update(w for w in (m.lower() for m in _WORD.findall(t)) if len(w) <= _MAX_WORD)
        by_key: dict[str, Counter[str]] = {}
        for w, n in counts.items():
            for key in {w.translate(_FOLD_Y), w.translate(_FOLD_I)}:
                by_key.setdefault(key, Counter())[w] += n
        by_t: dict[str, Counter[str]] = {}
        for w, n in counts.items():
            by_t.setdefault(w.translate(_FOLD_T), Counter())[w] += n
        words = {k: max(c.items(), key=lambda kv: (kv[1], kv[0]))[0] for k, c in by_key.items()}
        words_t = {k: max(c.items(), key=lambda kv: (kv[1], kv[0]))[0] for k, c in by_t.items()}
        grams: Counter[str] = Counter()
        pad = "^" * (order - 1)
        for w, n in counts.items():
            s = pad + w + "$"
            for i in range(order - 1, len(s)):
                for o in range(1, order + 1):
                    g = s[i - o + 1 : i + 1]
                    grams[g] += n
                    grams["\x00" + g[:-1]] += n  # context count, kept in the same table
        return cls(words, words_t, dict(grams), order)

    def _logp(self, hist: str, c: str) -> float:
        penalty = 0.0
        for o in range(self.order, 0, -1):
            h = hist[len(hist) - (o - 1) :] if o > 1 else ""
            n = self.ngrams.get(h + c, 0)
            if n:
                return penalty + math.log(n / self.ngrams["\x00" + h])
            penalty += _BACKOFF
        return penalty - math.log(_ALPHABET)

    def restore_word(self, word: str, translit: bool = False) -> str:
        """Lower-case word → its most likely Kazakh spelling (itself if nothing is better).

        Keyboard mode touches only words without Kazakh letters. Translit mode (Cyrillic read back from keyboard
        translit) keeps the Kazakh letters the reading already produced (q → қ) and treats и/і/й/ы as one class."""
        if len(word) > _MAX_WORD or (not translit and any(c in KK_LETTERS for c in word)):
            return word
        table, alt = (self.words_translit, _ALT_T) if translit else (self.words, _ALT)
        key = word.translate(_FOLD_T) if translit else word
        if key in table:
            return table[key]
        if not self.ngrams:
            return word
        hyps = [("^" * (self.order - 1), 0.0)]
        for ch in word:
            nxt = [(h + c, s + self._logp(h, c)) for h, s in hyps for c in alt.get(ch, ch)]
            hyps = sorted(nxt, key=lambda x: (-x[1], x[0]))[:BEAM]
        best = max(hyps, key=lambda x: (x[1] + self._logp(x[0], "$"), x[0]))
        return best[0][self.order - 1 :]

    def looks_kazakh(self, text: str) -> bool:
        """Corpus evidence for Kazakh typed without its letters: at least GATE_WORDS words, and GATE_SHARE of all words,
        are spelled with Kazakh letters in the user's own Kazakh texts. Catches formal Kazakh the langid word list lacks.
        """
        words = [w.lower() for w in _WORD.findall(text)]
        hits = sum(
            not any(c in KK_LETTERS for c in w) and any(c in KK_LETTERS for c in self.words.get(w, "")) for w in words
        )
        return hits >= GATE_WORDS and hits >= GATE_SHARE * len(words)

    def restore(self, text: str, translit: bool = False) -> str:
        """Restore every word; letter case of the first letter is kept, everything else in `text` is untouched."""

        def one(m: re.Match[str]) -> str:
            w = m.group(0)
            r = self.restore_word(w.lower(), translit)
            return r[:1].upper() + r[1:] if w[:1].isupper() else r

        return _WORD.sub(one, text)

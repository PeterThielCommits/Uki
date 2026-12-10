"""The Latin-typed PII corpus: gold spans point at the planted value, and the original corpus is unchanged."""

import hashlib
import json

from uki.synth.pii_corpus import build_corpus
from uki.synth.pii_corpus_translit import LANGS, TYPES, build_translit_corpus


def test_gold_spans_hold_the_planted_value_and_text_is_latin() -> None:
    items = build_translit_corpus(n_per_cell=5, n_adv=4, n_neg=4, seed=1)
    assert {it.lang for it in items} == set(LANGS)
    assert {g.type for it in items for g in it.gold} == set(TYPES)
    for it in items:
        assert not any("а" <= c <= "я" or c in "әғқңөұүһі" for c in it.text.lower()), it.text
        for g in it.gold:
            assert 0 <= g.start < g.end <= len(it.text) and it.text[g.start : g.end].strip()


def test_original_corpus_is_unchanged() -> None:
    """The negatives helper was split out; the original corpus must be byte-identical (same rng consumption)."""
    items = build_corpus(n_per_cell=3, n_adv=3, n_neg=6, seed=42)
    blob = json.dumps([(i.subset, i.lang, i.text, [(g.start, g.end, g.type) for g in i.gold]) for i in items],
                      ensure_ascii=False)  # fmt: skip
    assert hashlib.sha256(blob.encode()).hexdigest() == ORIGINAL


ORIGINAL = "47b2e5b90423b91917c27035934a08eb66981df7284f6ac2bd9bbbaef9967a09"  # build_corpus before the split

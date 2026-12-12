"""Style closeness that ignores the topic and the length, and the test that it can tell authors apart (ADR-0030).

`eval.before_after` scores an answer by the cosine of its character 3-gram profile against the owner's replies. That
number has two flaws, both measured on synthetic authors with a known answer (tests/unit/test_style_metric.py):
it rewards the *subject* (an answer that repeats the owner's topic words looks "closer"), and it depends on the
*length* (a short text has a noisy profile, so a long foreign text beats the owner's own short one: leave-one-out
AUC 0.25, worse than chance). This module replaces both.

1. Topic out, by *text distortion* (Stamatatos 2017, authorship attribution): every word outside a closed class of
   function words (prepositions, conjunctions, particles, pronouns: Russian, Kazakh, English) is replaced by a mask of
   the same length, case and script (`x`/`X` per Cyrillic letter, `l`/`L` per Latin one, `#` per digit). Function words, punctuation,
   line breaks and capitals stay. What is left is habits: punctuation, word lengths, capitals, list shape. The owner's
   own frequent words are NOT kept by default: on a small corpus they are mostly the subject the owner writes about.
2. Length out, by a *language model*: a character 3-gram model of the owner's distorted texts (Witten-Bell
   smoothing, no parameters) scores a text by its mean cross-entropy per character. A mean per character does not
   depend on how long the text is. `closeness` = minus that, in bits per character (closer to 0 = more like the owner).

A style metric is only worth reading if it separates the author from other text, so the module also measures that:
`loo_auc` asks, for each of the owner's texts, whether it scores closer to the model built from the owner's *other*
texts than foreign text does (leave-one-out AUC, 0.5 = chance). On a real export the foreign text is the base model's
own answers, which is the very decision the metric serves. An AUC near 0.5 means "do not trust the style numbers for
this owner", whatever they say. A LM also likes repetition (a looping answer is predictable), so degenerate answers
are counted separately by the benches (`looped`), and they sit in the foreign set of the AUC.
Pure standard library, no tokenizer, any script.
"""

from __future__ import annotations

import math
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uki.eval.before_after import cosine, profile

_WORD = re.compile(r"\w+")
_BLANKS = re.compile(r"[ \t]+")
DEFAULT_OWNER_K = 0  # owner's own frequent words added to the closed class; 0 = none (see the module docstring)
ORDER = 3  # characters of context + 1; higher needs more text than a phone chat has
_BOS, _EOS = "\x02", "\x03"

# Closed-class words only: none of them names a subject. Compared case-folded, "ё" as "е".
_RU = """и в во не что он на я с со как а то все всё она так его но да ты к у же вы за бы по только ее её мне было вот от
меня еще ещё нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь
там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе
под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее неё сейчас были
куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них какая
много разве три эту моя впрочем свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
это также поэтому который которые которая которое очень каждый свой наш ваш их""".split()  # noqa: SIM905
_KK = """және мен бен пен да де та те ол олар біз сіз сен бұл осы сол не неге қалай қайда қашан кім қандай үшін туралы
бойынша арқылы дейін кейін бұрын ғана тек әрі бірақ алайда себебі егер онда мұнда анау мынау әр бар жоқ емес өте көп
аз бір екі сияқты қарай соң сонымен яғни немесе болса болып болды деп деген""".split()  # noqa: SIM905
_EN = """the a an and or but of to in on at for with is are was were be been it this that these those i you he she we they
not no as by from so if then than too very just also""".split()  # noqa: SIM905


def _fold(word: str) -> str:
    return word.lower().replace("ё", "е")


FUNCTION_WORDS: frozenset[str] = frozenset(_fold(w) for w in (*_RU, *_KK, *_EN))


def owner_words(texts: Sequence[str], k: int) -> frozenset[str]:
    """The owner's `k` most frequent words, counted only if they occur in at least two of the texts (a word repeated
    inside one long post is that post's topic, not the owner's habit); with fewer than 4 texts one text is enough.
    Mostly subject words on a small corpus, hence off by default."""
    tf: Counter[str] = Counter()
    df: Counter[str] = Counter()
    for t in texts:
        ws = [_fold(w) for w in _WORD.findall(t)]
        tf.update(ws)
        df.update(set(ws))
    need = 2 if len(texts) >= 4 else 1
    return frozenset(sorted((w for w in tf if df[w] >= need), key=lambda w: (-tf[w], w))[:k])


def _latin(c: str) -> bool:
    return "a" <= c.lower() <= "z"


def _mask(word: str) -> str:
    """`x`/`X` per Cyrillic (any non-Latin) letter, `l`/`L` per Latin one, `#` per digit: the script is a habit too."""
    return "".join("#" if c.isdigit() else ("L" if c.isupper() else "l") if _latin(c) else "X" if c.isupper() else "x" for c in word)


def distort(text: str, keep: frozenset[str]) -> str:
    """Mask every word outside `keep` (same length, case kept as x / X / #); blanks collapse to one space, while
    punctuation, capitals of the kept words and line breaks stay."""
    masked = _WORD.sub(lambda m: m.group(0) if _fold(m.group(0)) in keep else _mask(m.group(0)), text)
    return _BLANKS.sub(" ", masked).strip()


@dataclass(frozen=True)
class StyleModel:
    """Character `ORDER`-gram model of the owner's distorted texts, interpolated by Witten-Bell (parameter-free)."""

    keep: frozenset[str]
    counts: tuple[Counter[str], ...]  # counts[o]: occurrences of (context of o chars + next char)
    contexts: tuple[Counter[str], ...]  # contexts[o]: occurrences of the context of o chars
    followers: tuple[Counter[str], ...]  # followers[o]: distinct next chars seen after the context
    vocab: int  # distinct characters + 1 for the unseen
    n_texts: int

    @staticmethod
    def build(texts: Sequence[str], owner_k: int = DEFAULT_OWNER_K) -> StyleModel:
        if not texts:
            raise ValueError("a style model needs the owner's own texts")
        keep = FUNCTION_WORDS | owner_words(texts, owner_k) if owner_k > 0 else FUNCTION_WORDS
        docs = [_BOS * (ORDER - 1) + distort(t, keep) + _EOS for t in texts]
        counts = tuple(Counter[str]() for _ in range(ORDER))
        contexts = tuple(Counter[str]() for _ in range(ORDER))
        followers = tuple(Counter[str]() for _ in range(ORDER))
        for s in docs:
            for i in range(ORDER - 1, len(s)):
                for o in range(ORDER):
                    h, c = s[i - o : i], s[i]
                    if counts[o][h + c] == 0:
                        followers[o][h] += 1
                    counts[o][h + c] += 1
                    contexts[o][h] += 1
        return StyleModel(keep, counts, contexts, followers, len({c for s in docs for c in s}) + 1, len(texts))

    def _p(self, history: str, c: str) -> float:
        p = 1.0 / self.vocab  # below order 0: uniform over the alphabet
        for o in range(ORDER):
            h = history[len(history) - o :] if o else ""
            total, kinds = self.contexts[o][h], self.followers[o][h]
            if total:
                p = (self.counts[o][h + c] + kinds * p) / (total + kinds)
        return p

    def closeness(self, text: str) -> float:
        """Minus the mean cross-entropy per character in bits (<= 0; closer to 0 = more like the owner). A text with
        nothing left to score is as far as a uniform guess."""
        s = _BOS * (ORDER - 1) + distort(text, self.keep) + _EOS
        if len(s) <= ORDER:
            return -math.log2(self.vocab)
        bits = sum(math.log2(self._p(s[:i], s[i])) for i in range(ORDER - 1, len(s)))
        return bits / (len(s) - ORDER + 1)


_URL = re.compile(r"https?://|www\.")
_LIST_LINE = re.compile(r"\s*(\d+[.)]|[-•*▪●✔✅])\s")


def _rate(count: float, text: str, per: int) -> float:
    return per * count / max(1, len(text))


def _share(part: int, whole: int) -> float:
    return part / max(1, whole)


# Habits you can read off a text without a model. Each is a per-text rate or share; the profile is their mean.
HABITS: dict[str, Callable[[str], float]] = {
    "latin_share": lambda t: _share(sum(_latin(c) for c in t), sum(c.isalpha() for c in t)),
    "digits_per_100ch": lambda t: _rate(sum(c.isdigit() for c in t), t, 100),
    "urls_per_1000ch": lambda t: _rate(len(_URL.findall(t)), t, 1000),
    "markdown_bold_per_1000ch": lambda t: _rate(t.count("**") // 2, t, 1000),
    "list_line_share": lambda t: _share(sum(bool(_LIST_LINE.match(ln)) for ln in t.split("\n")), len(t.split("\n"))),
    "newlines_per_100ch": lambda t: _rate(t.count("\n"), t, 100),
    "commas_per_100ch": lambda t: _rate(t.count(","), t, 100),
    "exclamations_per_100ch": lambda t: _rate(t.count("!"), t, 100),
    "questions_per_100ch": lambda t: _rate(t.count("?"), t, 100),
    "emoji_per_100ch": lambda t: _rate(sum(ord(c) > 0x2190 and not c.isalpha() for c in t), t, 100),
    "capital_share": lambda t: _share(sum(c.isupper() for c in t), sum(c.isalpha() for c in t)),
    "ends_with_period": lambda t: float(t.rstrip().endswith(".")),
}  # fmt: skip


def habit_profile(texts: Sequence[str]) -> dict[str, float]:
    """Mean of every habit over the texts; blank texts are skipped (nothing to read)."""
    kept = [t for t in texts if t.strip()]
    if not kept:
        raise ValueError("no text to profile")
    return {name: statistics.fmean(f(t) for t in kept) for name, f in HABITS.items()}


def habit_shift(owner: Sequence[str], base: Sequence[str], tuned: Sequence[str], material: float = 0.25) -> list[dict[str, float | str | bool]]:
    """Per habit: did the tuned answers move toward the owner? `closed` = (tuned - base) / (owner - base): 0 = no
    move, 1 = reached the owner, < 0 = moved away. A habit counts (`material`) only when owner and base differ by more
    than `material` of their mean size, otherwise there is nothing to move toward and `closed` is meaningless."""
    o, b, t = habit_profile(owner), habit_profile(base), habit_profile(tuned)
    out: list[dict[str, float | str | bool]] = []
    for name in HABITS:
        gap = o[name] - b[name]
        scale = (abs(o[name]) + abs(b[name])) / 2
        mat = scale > 0 and abs(gap) > material * scale
        out.append({"habit": name, "owner": o[name], "base": b[name], "tuned": t[name], "material": mat,
                    "closed": (t[name] - b[name]) / gap if mat else 0.0})  # fmt: skip
    return out


def raw_closeness(text: str, owner_texts: Sequence[str]) -> float:
    """The metric of `eval.before_after` (topic and length included), kept so the two can be compared on the same texts."""
    return cosine(profile([text]), profile(owner_texts))


def _auc_of(pos: float, negs: Sequence[float]) -> float:
    return sum(1.0 if pos > n else 0.5 if pos == n else 0.0 for n in negs) / len(negs)


def _bootstrap(values: Sequence[float], seed: int, n_boot: int) -> tuple[float, float]:
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def loo_auc(
    own: Sequence[str],
    other: Sequence[str],
    score: Callable[[str, Sequence[str]], float] | None = None,
    owner_k: int = DEFAULT_OWNER_K,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, float]:
    """Leave-one-out AUC of "owner text vs foreign text": for each owner text, build the model from the other owner
    texts and ask whether the held-out text scores above the foreign texts. `score(text, reference_texts)` defaults to
    the style model (`owner_k` as in `StyleModel.build`); pass `raw_closeness` for the topic-and-length-mixed one.
    CI: bootstrap over the owner's texts."""
    if len(own) < 3 or not other:
        raise ValueError("need >= 3 owner texts (a reference of >= 2 is left after leaving one out) and foreign text")
    per_text: list[float] = []
    for i, text in enumerate(own):
        rest = [t for j, t in enumerate(own) if j != i]
        if score is None:
            model = StyleModel.build(rest, owner_k)
            per_text.append(_auc_of(model.closeness(text), [model.closeness(o) for o in other]))
        else:
            per_text.append(_auc_of(score(text, rest), [score(o, rest) for o in other]))
    lo, hi = _bootstrap(per_text, seed, n_boot)
    return {"auc": statistics.fmean(per_text), "ci_lo": lo, "ci_hi": hi, "n_own": float(len(own)),
            "n_other": float(len(other))}  # fmt: skip


def paired_summary(
    base: Sequence[float], tuned: Sequence[float], clusters: Sequence[str] | None = None, seed: int = 42,
    n_boot: int = 2000, higher_is_better: bool = True,  # fmt: skip
) -> dict[str, float]:
    """Tuned minus base, one pair per prompt (closeness: higher is better; NLL: pass `higher_is_better=False`). The CI
    resamples whole conversations when `clusters` is given (answers to prompts of one chat are not independent), else
    single prompts."""
    if len(base) != len(tuned) or not base:
        raise ValueError("need equal, non-empty score lists")
    deltas = [t - b for b, t in zip(base, tuned, strict=True)]
    groups: dict[str, list[float]] = {}
    for i, d in enumerate(deltas):
        groups.setdefault(clusters[i] if clusters is not None else str(i), []).append(d)
    pools = list(groups.values())
    rng = random.Random(seed)  # noqa: S311
    boots = sorted(statistics.fmean([d for g in rng.choices(pools, k=len(pools)) for d in g]) for _ in range(n_boot))
    return {"n": float(len(deltas)), "clusters": float(len(pools)), "mean_base": statistics.fmean(base),
            "mean_tuned": statistics.fmean(tuned), "mean_delta": statistics.fmean(deltas),
            "ci_lo": boots[int(0.025 * n_boot)], "ci_hi": boots[int(0.975 * n_boot) - 1],
            "tuned_better": float(sum((d > 0) == higher_is_better and d != 0 for d in deltas)),
            "base_better": float(sum((d < 0) == higher_is_better and d != 0 for d in deltas))}  # fmt: skip


def gap_closed(base: Sequence[float], tuned: Sequence[float], owner: Sequence[float]) -> float | None:
    """Share of the base→owner distance the tuned answers cover: 0 = no better than base, 1 = as close as the owner's
    own held-out replies; None when the owner's replies are not closer than the base (nothing to close)."""
    gap = statistics.fmean(owner) - statistics.fmean(base)
    if not math.isfinite(gap) or gap <= 0:
        return None
    return (statistics.fmean(tuned) - statistics.fmean(base)) / gap


def length_ratio(answers: Sequence[str], owner_texts: Sequence[str]) -> float:
    """Median answer length over median owner text length (characters): how far the answers are from the owner's size."""
    return statistics.median(len(a) for a in answers) / max(1, statistics.median(len(t) for t in owner_texts))

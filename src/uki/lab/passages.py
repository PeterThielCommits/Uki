"""Belebele passages as general-NLL / null-night examples (lab-only; no torch, so unit-testable).

Belebele has 900 questions over 488 passages, so row indices that differ can still share a passage, and every passage
exists in every language (same `link`) while rows are NOT aligned by index across languages. Splits are therefore
disjoint by passage (`link`) across all languages: a null night must never train on any language's version of a
passage that the MC eval or the general-NLL set reads (`exclude` carries the other languages' links).
Every example must also survive encoding at max_len (`ok`): since review 3 the encoder drops an over-long target
instead of scoring a headless fragment, and a Kazakh passage cut at 300 chars rarely fits 128 Qwen tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from uki.dataset.types import Example, Msg

GEN_PROMPT = "Продолжи текст."
GEN_CHARS = 140  # as in w3_lab_lora: every ru/kk Belebele passage fits max_len=128 at this cut (Qwen3 tokenizer)

Lang = Literal["ru", "kk"]
Accept = Callable[[Example], bool]


def passage_example(text: str, lang: Lang, source: str, link: str) -> Example:
    return Example("general", lang, (Msg("user", GEN_PROMPT, False), Msg("assistant", text, True)), (source, link))


def scorable(exs: Sequence[Example], ok: Accept) -> list[Example]:
    """The examples `ok` accepts (i.e. that encode at max_len); order kept."""
    return [e for e in exs if ok(e)]


@dataclass(frozen=True)
class PassageSplit:
    mc_idx: list[int]  # rows for the multiple-choice eval
    general: list[Example]  # general-NLL probe set
    null: list[Example]  # null-night training set
    skipped_shared: int  # rows skipped because their passage is already used (any language's MC, general or null)
    skipped_too_long: int  # rows skipped because the cut passage does not encode at max_len


def split_passages(
    rows: Sequence[Mapping[str, Any]],
    order: Sequence[int],
    lang: Lang,
    code: str,
    *,
    n_mc: int,
    n_gen: int,
    n_null: int,
    ok: Accept,
    chars: int = GEN_CHARS,
    exclude: frozenset[str] = frozenset(),
) -> PassageSplit:
    """MC = first n_mc rows of `order`; then general and null take the next unused, scorable passages, in order.

    `exclude`: links already used elsewhere (other languages' MC/general/null); never picked here."""
    if sorted(order) != list(range(len(rows))):
        raise ValueError("order must be a permutation of the row indices")
    mc_idx = list(order[:n_mc])
    used = {rows[i]["link"] for i in mc_idx} | set(exclude)
    picked: list[Example] = []
    shared = too_long = 0
    for i in order[n_mc:]:
        if len(picked) == n_gen + n_null:
            break
        link = rows[i]["link"]
        if link in used:
            shared += 1
            continue
        ex = passage_example(rows[i]["flores_passage"][:chars], lang, f"bb:{code}:{i}", link)
        if not ok(ex):
            too_long += 1
            continue
        used.add(link)
        picked.append(ex)
    if len(picked) < n_gen + n_null:
        raise ValueError(f"only {len(picked)} scorable unused {code} passages; need {n_gen + n_null}")
    return PassageSplit(mc_idx, picked[:n_gen], picked[n_gen:], shared, too_long)

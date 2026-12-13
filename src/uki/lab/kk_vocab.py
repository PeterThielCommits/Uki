"""[LAB] Kazakh vocabulary extension of a byte-level BPE tokenizer (ADR-0038). Needs `tokenizers`, no torch.

`extend_bpe` trains a byte-level BPE on Kazakh training text with the base tokenizer's own normaliser and
pre-tokeniser and appends its merges to the base `tokenizer.json`: the new tokens get ids after every existing one, and
the base merges keep priority, so text the base already cut well (Russian, English, code) is cut the same way.

The trap it avoids: `tokenizers` numbers the added (special) tokens from the model vocab's *size* when it loads a
tokenizer, not from the ids written in the JSON. Grow the vocab and `<|im_end|>` lands on a new Kazakh token, the
chat template breaks and decode drops words. Every added token is therefore pinned into the model vocab at its own id
before anything is appended, and `check_extension` refuses a result that moved one.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from tokenizers import Tokenizer, models, pre_tokenizers, trainers


@dataclass(frozen=True)
class Extension:
    json: str  # the extended tokenizer.json
    new_tokens: tuple[str, ...]  # byte-level strings, in id order
    first_id: int  # id of new_tokens[0]


def extend_bpe(base_json: str, train: Iterable[str], k: int, min_frequency: int = 2) -> Extension:
    j = json.loads(base_json)
    if j["model"].get("type") != "BPE":
        raise ValueError("only a BPE tokenizer can be extended with merges")
    vocab: dict[str, int] = j["model"]["vocab"]
    for t in j.get("added_tokens", []):
        vocab.setdefault(t["content"], t["id"])
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("base vocab ids are not contiguous after pinning the added tokens")
    first = len(vocab)
    if k == 0:
        return Extension(json.dumps(j, ensure_ascii=False), (), first)
    ref = Tokenizer.from_str(base_json)
    bpe = Tokenizer(models.BPE())
    bpe.normalizer = ref.normalizer
    bpe.pre_tokenizer = ref.pre_tokenizer
    trainer = trainers.BpeTrainer(vocab_size=256 + 4 * k, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False, min_frequency=min_frequency)  # fmt: skip
    bpe.train_from_iterator(train, trainer)
    merges = j["model"]["merges"]
    as_pairs = bool(merges) and isinstance(merges[0], list)
    have = {tuple(m) if as_pairs else tuple(m.split(" ", 1)) for m in merges}
    new: list[str] = []
    for m in json.loads(bpe.to_str())["model"]["merges"]:
        a, b = m if isinstance(m, list) else m.split(" ", 1)
        if a not in vocab or b not in vocab or (a, b) in have:
            continue
        tok = a + b
        if tok not in vocab:
            if len(new) == k:
                break
            vocab[tok] = first + len(new)
            new.append(tok)
        merges.append([a, b] if as_pairs else f"{a} {b}")
        have.add((a, b))
    if len(new) < k:
        raise ValueError(f"only {len(new)} new tokens in the training text for k={k}")
    return Extension(json.dumps(j, ensure_ascii=False), tuple(new), first)


def check_extension(base_json: str, ext: Extension, texts: Sequence[str]) -> None:
    """Raise unless every special token kept its id and every text round-trips exactly."""
    tk = Tokenizer.from_str(ext.json)
    moved = {t["content"]: (t["id"], tk.token_to_id(t["content"])) for t in json.loads(base_json).get("added_tokens", [])
             if tk.token_to_id(t["content"]) != t["id"]}  # fmt: skip
    if moved:
        raise ValueError(f"special tokens moved: {moved}")
    for i, tok in enumerate(ext.new_tokens):
        if tk.token_to_id(tok) != ext.first_id + i:
            raise ValueError(f"new token {tok!r} is not at id {ext.first_id + i}")
    for t in texts:
        if tk.decode(tk.encode(t, add_special_tokens=False).ids, skip_special_tokens=False) != t:
            raise ValueError(f"text does not round-trip: {t[:60]!r}")


def init_pieces(base_json: str, ext: Extension) -> list[list[int]]:
    """For each new token, the base-tokenizer ids its text is cut into: its embedding starts as their mean."""
    base = Tokenizer.from_str(base_json)
    dec = Tokenizer.from_str(ext.json)
    out = []
    for i in range(len(ext.new_tokens)):
        text = dec.decode([ext.first_id + i], skip_special_tokens=False)
        ids = base.encode(text, add_special_tokens=False).ids
        if not ids:
            raise ValueError(f"new token {i} decodes to text the base cannot encode")
        out.append(ids)
    return out

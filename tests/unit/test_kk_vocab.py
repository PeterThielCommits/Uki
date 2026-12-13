"""uki.lab.kk_vocab: Kazakh BPE extension keeps special-token ids, round-trips text and shortens Kazakh."""

from __future__ import annotations

import json

import pytest
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from uki.lab.kk_vocab import Extension, check_extension, extend_bpe, init_pieces

RU = ["Мама мыла раму, а папа читал газету в саду. " * 3, "Сегодня хорошая погода и тёплый ветер. " * 3]
KK = [
    "Қазақстан Республикасы — Орталық Азиядағы мемлекет. Қазақ халқының мәдениеті бай. " * 3,
    "Абай Құнанбайұлы қазақ әдебиетінің негізін қалаған ұлы ақын әрі ойшыл болды. " * 3,
    "Мектепте балалар қазақ тілін, әдебиетін және тарихын оқиды. Ұстаздар өнеге көрсетеді. " * 3,
]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


@pytest.fixture(scope="module")
def base_json() -> str:
    """A small byte-level BPE trained on Russian only, with special tokens added after its vocab (Qwen's layout)."""
    tk = Tokenizer(models.BPE())
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(
        RU * 5,
        trainers.BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False),
    )
    tk.add_special_tokens(SPECIALS)
    return tk.to_str()


def _ids(j: str, t: str) -> list[int]:
    return Tokenizer.from_str(j).encode(t, add_special_tokens=False).ids


def test_naive_growth_moves_special_tokens(base_json: str) -> None:
    """The trap itself: appending to the vocab without pinning shifts every special token on reload."""
    j = json.loads(base_json)
    before = {t["content"]: t["id"] for t in j["added_tokens"]}
    j["model"]["vocab"]["ĠnewtokenX"] = max(before.values()) + 1
    reloaded = Tokenizer.from_str(json.dumps(j))
    assert any(reloaded.token_to_id(s) != i for s, i in before.items())


def test_extension_keeps_special_ids_and_round_trips(base_json: str) -> None:
    ext = extend_bpe(base_json, KK * 4, 30)
    check_extension(base_json, ext, KK + RU + ["<|im_start|>user\nСәлем<|im_end|>"])
    tk = Tokenizer.from_str(ext.json)
    for t in json.loads(base_json)["added_tokens"]:
        assert tk.token_to_id(t["content"]) == t["id"]
    assert len(ext.new_tokens) == 30 and ext.first_id == len(json.loads(base_json)["model"]["vocab"]) + len(SPECIALS)


def test_extension_shortens_kazakh_and_not_lengthens_russian(base_json: str) -> None:
    ext = extend_bpe(base_json, KK * 4, 60)
    kk_text, ru_text = KK[0], RU[0]
    assert len(_ids(ext.json, kk_text)) < len(_ids(base_json, kk_text))
    assert len(_ids(ext.json, ru_text)) <= len(_ids(base_json, ru_text))


def test_k_zero_changes_no_cut(base_json: str) -> None:
    ext = extend_bpe(base_json, KK, 0)
    assert ext.new_tokens == () and all(_ids(ext.json, t) == _ids(base_json, t) for t in KK + RU)


def test_asking_for_more_tokens_than_the_text_has_fails(base_json: str) -> None:
    with pytest.raises(ValueError, match="only"):
        extend_bpe(base_json, ["әә"], 500)


def test_non_bpe_is_refused() -> None:
    wl = Tokenizer(models.WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]"))
    with pytest.raises(ValueError, match="BPE"):
        extend_bpe(wl.to_str(), KK, 5)


def test_check_extension_catches_a_moved_special(base_json: str) -> None:
    ext = extend_bpe(base_json, KK * 4, 10)
    j = json.loads(ext.json)
    im_end = next(t for t in j["added_tokens"] if t["content"] == "<|im_end|>")
    del j["model"]["vocab"]["<|im_end|>"]  # undo the pin for one special token
    bad = Extension(json.dumps(j), ext.new_tokens, ext.first_id)
    with pytest.raises(ValueError):
        check_extension(base_json, bad, KK)
    assert im_end["id"] > 0


def test_init_pieces_rebuild_each_new_token_from_base_ids(base_json: str) -> None:
    ext = extend_bpe(base_json, KK * 4, 20)
    base, new = Tokenizer.from_str(base_json), Tokenizer.from_str(ext.json)
    for i, ids in enumerate(init_pieces(base_json, ext)):
        assert ids and base.decode(ids) == new.decode([ext.first_id + i])

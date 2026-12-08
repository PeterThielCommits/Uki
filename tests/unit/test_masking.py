from uki.dataset.types import Example, Msg
from uki.train.masking import IGNORE, ChatTemplate, encode_example


def _enc(s: str) -> list[int]:
    return [ord(c) % 997 for c in s]


def _ex() -> Example:
    return Example(
        "style", "ru",
        (Msg("user", "привет", False), Msg("assistant", "ну привет)", True)),
        ("a", "b"),
    )  # fmt: skip


def test_labels_only_on_train_messages() -> None:
    ids, labels = encode_example(_ex(), _enc, ChatTemplate(), max_len=512)
    assert len(ids) == len(labels)
    trained = [i for i, y in zip(ids, labels, strict=True) if y != IGNORE]
    assert trained == _enc("ну привет)") + _enc("<|im_end|>")
    assert labels[0] == IGNORE


def test_context_never_trained() -> None:
    ids, labels = encode_example(_ex(), _enc, ChatTemplate(), max_len=512)
    ctx_len = len(_enc("<|im_start|>user\nпривет<|im_end|>\n")) + len(_enc("<|im_start|>assistant\n"))
    assert all(y == IGNORE for y in labels[:ctx_len])


def test_truncation_keeps_the_target_tail() -> None:
    long_ctx = Example("style", "ru", (Msg("user", "а" * 2000, False), Msg("assistant", "ответ", True)), ("a", "b"))
    ids, labels = encode_example(long_ctx, _enc, ChatTemplate(), max_len=64)
    assert len(ids) == 64
    assert any(y != IGNORE for y in labels)


def test_example_without_trainable_tokens_is_none() -> None:
    ex = Example("style", "ru", (Msg("user", "а", False), Msg("assistant", "б", False)), ("a",))
    assert encode_example(ex, _enc, ChatTemplate(), max_len=64) is None

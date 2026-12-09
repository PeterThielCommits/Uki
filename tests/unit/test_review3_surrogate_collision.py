"""A real contact whose name is also a surrogate ("Тимур") must not survive the surrogate policy as itself:
the fixed point that keeps scrub idempotent would otherwise leave the real name in the training text."""

from uki.pii.scrub import ScrubContext, scrub
from uki.pii.surrogates import SURROGATE_SET, surrogate_for

SALT = b"s" * 32


def _ctx(*names: str) -> ScrubContext:
    return ScrubContext("other", known_other_names=names, names_policy="surrogate", salt=SALT)


def test_known_contact_named_like_a_surrogate_is_replaced() -> None:
    out = scrub("Тимур, позвони мне", _ctx("Тимур")).text
    assert "Тимур" not in out


def test_no_name_is_mapped_onto_a_known_contact() -> None:
    known = ("Тимур", "Вера")
    for name in ("Айдар", "Иван", "Пётр", "Сергей", "Мария", "Алия", "Ерлан"):
        assert surrogate_for(name, SALT, exclude=known) not in known


def test_scrub_stays_idempotent_with_excluded_surrogates() -> None:
    ctx = _ctx("Тимур", "Айдар")
    once = scrub("Тимур и Айдар идут в кино", ctx).text
    assert scrub(once, ctx).text == once


def test_free_surrogates_remain_fixed_points() -> None:
    free = sorted(SURROGATE_SET - {"Тимур"})
    assert all(surrogate_for(n, SALT, exclude=("Тимур",)) == n for n in free)


def test_api_key_with_iban_like_prefix_keeps_its_type() -> None:
    from uki.pii.detect import detect_spans

    for text in ("Запиши себе: токен sk-46BivcByJcmOy6dkAuh4V5youPnEmQ6i", "api sk-37XuQLgo1RDX8vtyVmZapRIclpbzUcO1"):
        spans = detect_spans(text)
        assert [s.type for s in spans] == ["api_key"], spans


def test_spaced_iban_country_code_still_detected() -> None:
    from uki.pii.detect import detect_spans

    assert [s.type for s in detect_spans("счёт KZ 86 125K ZT50 0410 0100")] == ["iban"]

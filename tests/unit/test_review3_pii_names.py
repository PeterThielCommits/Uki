"""Review 3: known names equal to a surrogate, names matched on the folded view; secret count in merged spans."""

from __future__ import annotations

import pytest

from uki.pii.scrub import ScrubContext, scrub


def _ctx(names: tuple[str, ...], policy: str = "label") -> ScrubContext:
    return ScrubContext(author_role="other", known_other_names=names, names_policy=policy, salt=b"s" * 16)  # type: ignore[arg-type]


def test_known_name_equal_to_surrogate_is_labelled() -> None:
    out = scrub("Тимур и Айдар придут, Тимуру позвони", _ctx(("Тимур", "Айдар"))).text
    assert "Тимур" not in out, out
    assert out.count("[PERSON]") == 3


def test_surrogate_policy_stays_idempotent_with_surrogate_named_contacts() -> None:
    ctx = _ctx(("Тимур", "Айдар", "Нина"), "surrogate")
    once = scrub("Айдар, Нина и Тимур придут", ctx).text
    assert "Айдар" not in once
    assert scrub(once, ctx).text == once


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Ай­дар позвонит", "Айдар"),
        ("Ай​дар позвонит", "Айдар"),
        ("Петр позвонит", "Пётр"),
        ("Пётр позвонит", "Петр"),
        ("Нуржан позвонит", "Нұржан"),
        ("Иван Петров позвонит", "Иван Петров"),
    ],
)
def test_name_variants_on_folded_view(text: str, name: str) -> None:
    out = scrub(text, _ctx((name,))).text
    assert out == "[PERSON] позвонит", out


def test_two_secrets_in_one_merged_span_count_twice() -> None:
    ctx = ScrubContext(author_role="other", salt=b"s" * 16)
    res = scrub("пароль: 4400430123456789,900101300007", ctx)
    assert "4400430123456789" not in res.text and "900101300007" not in res.text
    assert res.dropped, res.counts
    assert not scrub("карта 4400 4301 2345 6789, переведи", ctx).dropped

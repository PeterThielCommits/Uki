from uki.pii.report import PIIReport
from uki.pii.scrub import ScrubContext, scrub


def test_secret_replaced_with_typed_label() -> None:
    res = scrub("карта 4111 1111 1111 1111, переведи", ScrubContext(salt=b"t", author_role="user"))
    assert "4111" not in res.text
    assert "[CARD]" in res.text
    assert res.counts["card"] == 1 and not res.dropped


def test_dense_secrets_drop_example() -> None:
    res = scrub("карта 4111 1111 1111 1111, пароль: Qwerty!2024", ScrubContext(salt=b"t", author_role="user"))
    assert res.dropped


def test_other_names_get_consistent_surrogates() -> None:
    ctx = ScrubContext(author_role="user", known_other_names=("Айгерим",), salt=b"local-salt")
    a = scrub("Айгерим придёт", ctx)
    b = scrub("скажи Айгерим, что всё ок", ctx)
    assert "Айгерим" not in a.text
    sur = a.text.split()[0]
    assert sur in b.text


def test_report_has_counts_only() -> None:
    res = scrub("пиши на test.user@example.org", ScrubContext(salt=b"t", author_role="other"))
    rep = PIIReport.from_results([res])
    blob = rep.to_json()
    assert "example.org" not in blob and "test.user" not in blob
    assert rep.by_type["email"] == 1


def test_contacts_masked() -> None:
    res = scrub("звони +7 701 123 45 67", ScrubContext(salt=b"t", author_role="other"))
    assert res.text == "звони [PHONE]"


def test_labels_are_not_redetected_after_secret_markers() -> None:
    first = scrub("пароль: Qwerty!2024 и всё", ScrubContext(salt=b"t", author_role="user"))
    assert first.text == "пароль: [PASSWORD] и всё"
    again = scrub(first.text, ScrubContext(salt=b"t", author_role="user"))
    assert again.text == first.text and not again.counts

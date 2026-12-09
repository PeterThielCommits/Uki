import pytest

from uki.eval.pii_metrics import aggregate, evaluate
from uki.synth.pii_corpus import Gold, Item

CARD = "4111111111111111"


def _card_item(prefix: str = "карта ") -> Item:
    return Item("positive", "ru", f"{prefix}{CARD}", (Gold(len(prefix), len(prefix) + 16, "card"),))


def test_fully_covered_gold_counts_as_leak_hit_and_typed_hit() -> None:
    res = evaluate([_card_item()])
    cell = res["cells"]["positive/ru/card"]
    assert (cell["n"], cell["leak_recall"], cell["typed_recall"]) == (1, 1.0, 1.0)
    assert res["precision"] == 1.0


def test_missed_gold_is_a_miss() -> None:
    item = Item("positive", "ru", "позвони Лейле Ахметовой", (Gold(8, 14, "person"),))  # unknown name, no NER
    assert evaluate([item])["cells"]["positive/ru/person"]["leak_recall"] == 0.0


def test_negative_items_report_false_positive_rate() -> None:
    clean = Item("negative", "ru", "сегодня хорошая погода", ())
    noisy = Item("negative", "ru", f"число {CARD} в тексте", ())
    res = evaluate([clean, noisy])
    assert res["negative_items"] == 2 and res["negative_fp_item_rate"] == 0.5
    assert res["precision"] == 0.0  # the only prediction overlaps no gold


def test_aggregate_merges_languages_and_keeps_wilson_lower_bound() -> None:
    res = evaluate([_card_item(), Item("positive", "kk", f"карта {CARD}", (Gold(6, 22, "card"),))])
    agg = aggregate(res["cells"], "positive")
    assert agg["card"]["n"] == 2 and agg["card"]["leak_recall"] == 1.0
    assert 0 < agg["card"]["ci95_low"] < 1
    assert aggregate(res["cells"], "adversarial") == {}


@pytest.mark.parametrize("subset", ["positive", "negative"])
def test_empty_input_does_not_divide_by_zero(subset: str) -> None:
    res = evaluate([])
    assert res["cells"] == {} and res["precision"] == 0.0 and res["negative_fp_item_rate"] == 0.0
    assert aggregate(res["cells"], subset) == {}

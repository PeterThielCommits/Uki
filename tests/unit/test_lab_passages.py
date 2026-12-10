"""W3 noise guard: Belebele splits are disjoint by passage (not row) and every example is scorable at max_len."""

from __future__ import annotations

import pytest

from uki.dataset.types import Example
from uki.lab.passages import passage_example, scorable, split_passages


def _rows(n: int, per_passage: int = 2) -> list[dict[str, str]]:
    """n rows, `per_passage` questions share each passage (as in Belebele: 900 rows, 488 passages)."""
    return [
        {"link": f"p{i // per_passage}", "flores_passage": f"passage {i // per_passage} " + "x" * 400} for i in range(n)
    ]


def _links(exs: list[Example]) -> set[str]:
    return {e.source_ref[1] for e in exs}


def test_mc_passages_never_reach_general_or_null() -> None:
    rows = _rows(60)
    sp = split_passages(rows, list(range(60)), "ru", "rus_Cyrl", n_mc=5, n_gen=4, n_null=8, ok=lambda _e: True)
    mc_links = {rows[i]["link"] for i in sp.mc_idx}
    assert sp.mc_idx == [0, 1, 2, 3, 4]
    assert not mc_links & _links(sp.general) and not mc_links & _links(sp.null)
    assert not _links(sp.general) & _links(sp.null)
    assert len(_links(sp.general)) == 4 and len(_links(sp.null)) == 8  # no passage twice
    assert sp.skipped_shared > 0


def test_unscorable_passages_are_skipped_and_counted() -> None:
    rows = _rows(40, per_passage=1)
    bad = {"p7", "p8", "p20"}
    sp = split_passages(rows, list(range(40)), "kk", "kaz_Cyrl", n_mc=5, n_gen=3, n_null=6,
                        ok=lambda e: e.source_ref[1] not in bad)  # fmt: skip
    assert not bad & (_links(sp.general) | _links(sp.null))
    assert sp.skipped_too_long == 2  # p20 is never reached: the split is full before it
    assert len(sp.general) == 3 and len(sp.null) == 6


def test_examples_are_cut_and_tagged() -> None:
    rows = _rows(20, per_passage=1)
    sp = split_passages(rows, list(range(20)), "kk", "kaz_Cyrl", n_mc=2, n_gen=1, n_null=1, ok=lambda _e: True,
                        chars=50)  # fmt: skip
    e = sp.general[0]
    assert e.kind == "general" and e.lang == "kk"
    assert e.messages[-1].train and len(e.messages[-1].content) == 50
    assert e.source_ref == ("bb:kaz_Cyrl:2", "p2")


def test_too_few_scorable_passages_fail_loudly() -> None:
    rows = _rows(20, per_passage=1)
    with pytest.raises(ValueError, match="scorable"):
        split_passages(rows, list(range(20)), "ru", "rus_Cyrl", n_mc=5, n_gen=4, n_null=8, ok=lambda _e: False)


def test_order_drives_the_split_deterministically() -> None:
    rows = _rows(50)
    order = [49 - i for i in range(50)]
    a = split_passages(rows, order, "ru", "rus_Cyrl", n_mc=4, n_gen=2, n_null=3, ok=lambda _e: True)
    b = split_passages(rows, order, "ru", "rus_Cyrl", n_mc=4, n_gen=2, n_null=3, ok=lambda _e: True)
    assert a == b and a.mc_idx == [49, 48, 47, 46]


def test_order_must_be_a_permutation_of_row_indices() -> None:
    rows = _rows(10)
    with pytest.raises(ValueError, match="order"):
        split_passages(rows, [0, 0, 1], "ru", "rus_Cyrl", n_mc=1, n_gen=1, n_null=1, ok=lambda _e: True)


def test_scorable_keeps_only_accepted_examples() -> None:
    exs = [passage_example("a", "ru", "bb:x:0", "p0"), passage_example("b", "ru", "bb:x:1", "p1")]
    assert scorable(exs, lambda e: e.source_ref[1] == "p1") == [exs[1]]


def test_excluded_links_are_never_picked() -> None:
    """Belebele passages are parallel across languages: the kk split must avoid every link the ru split uses."""
    rows = _rows(40, per_passage=1)
    sp = split_passages(rows, list(range(40)), "kk", "kaz_Cyrl", n_mc=2, n_gen=2, n_null=3, ok=lambda _e: True,
                        exclude=frozenset({"p2", "p3", "p5"}))  # fmt: skip
    assert not {"p2", "p3", "p5"} & (_links(sp.general) | _links(sp.null))
    assert sp.skipped_shared == 3

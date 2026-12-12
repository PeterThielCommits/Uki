"""ADR-0030: k-fold over whole conversations, so every example is held out once and no fold trains on its own chat."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.dataset.split import folds_by_conversation
from uki.dataset.types import Example, Msg


def ex(i: int, conv: str, refs: tuple[str, ...] | None = None, kind: str = "style") -> Example:
    return Example(kind, "ru", (Msg("user", f"q{i}", False), Msg("assistant", f"a{i}", True)),  # type: ignore[arg-type]
                   refs if refs is not None else (f"r{i}",), conversation=conv)  # fmt: skip


def pool(sizes: list[int]) -> list[Example]:
    out, n = [], 0
    for c, size in enumerate(sizes):
        for _ in range(size):
            out.append(ex(n, f"chat:{c}"))
            n += 1
    return out


def test_every_example_is_held_out_exactly_once_and_never_trained_on_in_its_own_fold() -> None:
    examples = pool([4, 3, 3, 2, 2, 1, 1])
    folds = folds_by_conversation(examples, 4, seed=42)
    holds = [e.id for _, h in folds for e in h]
    assert sorted(holds) == sorted(e.id for e in examples)  # a partition
    for train, hold in folds:
        assert hold and train
        assert not {e.id for e in train} & {e.id for e in hold}
        assert not {e.conversation for e in train} & {e.conversation for e in hold}  # no conversation on both sides


def test_a_conversation_is_never_split_and_sizes_stay_even() -> None:
    examples = pool([5, 5, 5, 5, 1, 1, 1, 1])
    folds = folds_by_conversation(examples, 4, seed=7)
    for _, hold in folds:
        convs = {e.conversation for e in hold}
        assert all(sum(e.conversation == c for e in examples) == sum(h.conversation == c for h in hold) for c in convs)
    sizes = sorted(len(h) for _, h in folds)
    assert sizes[-1] - sizes[0] <= 4  # the biggest group is 5: balance is as good as the groups allow


def test_shared_source_records_never_cross_the_split_and_documents_always_train() -> None:
    a, b = ex(0, "chat:0", ("m1", "m2")), ex(1, "chat:1", ("m2", "m3"))  # b's context reaches into a's record m2
    c = ex(2, "chat:2", ("m9",))
    doc = ex(3, "doc", ("d1",), kind="knowledge")
    overlap_doc = ex(4, "doc2", ("m1",), kind="knowledge")  # a document pair built from a held-out record
    folds = folds_by_conversation([a, b, c], 3, seed=1, always_train=[doc, overlap_doc])
    for train, hold in folds:
        refs = {r for e in hold for r in e.source_ref}
        assert not any(set(e.source_ref) & refs for e in train)
        assert not {e.id for e in hold} & {doc.id, overlap_doc.id}
    held_a = next(t for t, h in folds if a in h)
    assert doc in held_a and overlap_doc not in held_a and b not in held_a  # b shares m2 with the held-out a


def test_deterministic_and_validated() -> None:
    examples = pool([2, 2, 2, 2])
    assert folds_by_conversation(examples, 2, 5) == folds_by_conversation(examples, 2, 5)
    assert [h for _, h in folds_by_conversation(examples, 2, 5)] != [h for _, h in folds_by_conversation(examples, 2, 6)]
    for bad in (0, 1, 5):
        with pytest.raises(ValueError):
            folds_by_conversation(examples, bad, 5)


@settings(max_examples=100, deadline=None)
@given(sizes=st.lists(st.integers(1, 6), min_size=3, max_size=12), data=st.data(), seed=st.integers(0, 10**6))
def test_partition_property(sizes: list[int], data: st.DataObject, seed: int) -> None:
    examples = pool(sizes)
    k = data.draw(st.integers(2, len(sizes)))
    folds = folds_by_conversation(examples, k, seed)
    assert len(folds) == k
    assert sorted(e.id for _, h in folds for e in h) == sorted(e.id for e in examples)
    for train, hold in folds:
        assert hold
        assert not {e.conversation for e in train} & {e.conversation for e in hold}


def test_by_message_makes_folds_where_one_conversation_cannot() -> None:
    """One chat, four owner messages (m1..m4), each example's window reaches the message before it. Pieces of one long
    message share their target id and always travel together."""
    exs = [ex(0, "chat:0", ("m0", "m1")), ex(1, "chat:0", ("m1", "m2")), ex(2, "chat:0", ("m1", "m2")),  # m2 in two pieces
           ex(3, "chat:0", ("m2", "m3")), ex(4, "chat:0", ("m3", "m4"))]  # fmt: skip
    with pytest.raises(ValueError):
        folds_by_conversation(exs, 2, seed=1)  # a single conversation: no folds by conversation
    folds = folds_by_conversation(exs, 2, seed=1, by_message=True)
    assert sorted(e.id for _, h in folds for e in h) == sorted(e.id for e in exs)
    two_piece = [h for _, h in folds if any(e.source_ref[-1] == "m2" for e in h)]
    assert len(two_piece) == 1 and sum(e.source_ref[-1] == "m2" for e in two_piece[0]) == 2  # pieces stay together
    for train, hold in folds:  # the context guard still separates what shares a record
        assert not {r for e in train for r in e.source_ref} & {r for e in hold for r in e.source_ref}

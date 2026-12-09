import json

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.dedup import near_duplicates
from uki.dataset.knowledge import extract_knowledge
from uki.dataset.manifest import manifest_hash
from uki.dataset.split import split_by_conversation
from uki.dataset.style import style_examples
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.synth.personas import make_personas
from uki.synth.world import build_world


@pytest.fixture(scope="module")
def world_records():
    p = make_personas(24, 42)[4]
    w = build_world(p, seed=42, n_messages=700)
    ctx = ImportContext(p.owner_tg_id, "tg")
    tg = import_bytes("result.json", json.dumps(w.telegram, ensure_ascii=False).encode(), ctx).records
    notes = [r for n in w.notes for r in import_bytes(n.name, n.text.encode(), ctx).records]
    return p, tg, notes


def test_style_targets_are_user_and_others_masked(world_records) -> None:
    _, tg, _ = world_records
    ex = style_examples(tg, window=6, max_gap_s=6 * 3600)
    assert ex
    for e in ex:
        assert e.messages[-1].role == "assistant" and e.messages[-1].train
        assert all(not m.train for m in e.messages[:-1])
        assert e.kind == "style"
    assert all(is_valid("training_example.v1", e.to_dict()) for e in ex)


def test_forwarded_never_a_target(world_records) -> None:
    _, tg, _ = world_records
    fwd = {r.id for r in tg if r.meta.get("is_forwarded")}
    assert fwd
    for e in style_examples(tg, window=6, max_gap_s=6 * 3600):
        assert not (set(e.source_ref[-1:]) & fwd)


def test_knowledge_pairs_are_grounded_and_standalone(world_records) -> None:
    _, _, notes = world_records
    ex = extract_knowledge(notes)
    assert ex
    for e in ex:
        q, a = e.messages[0].content, e.messages[1].content
        assert "согласно тексту" not in q.lower() and "выше" not in q.lower()
        assert e.quality.get("grounded", 0) >= 0.8
        assert a


def test_near_duplicates_cluster() -> None:
    texts = ["привет, как дела у тебя сегодня?", "привет, как дела у тебя сегодня??", "совсем другой текст про погоду"]
    assert near_duplicates(texts, threshold=0.8) == {1}


def test_split_is_by_conversation_and_disjoint(world_records) -> None:
    _, tg, notes = world_records
    ex = style_examples(tg, 6, 6 * 3600) + extract_knowledge(notes)
    train, hold = split_by_conversation(ex, seed=42, holdout_frac=0.1, min_holdout=5)
    assert train and hold
    keys = lambda es: {  # noqa: E731
        k for e in es for k in e.source_ref
    }
    assert not (keys(train) & keys(hold))


def test_build_is_deterministic_and_manifest_hash_stable(world_records) -> None:
    p, tg, notes = world_records
    cfg = BuildConfig(seed=42, min_tokens=200, other_names=tuple(c.name for c in p.contacts))
    a = build_dataset([*tg, *notes], cfg)
    b = build_dataset([*tg, *notes], cfg)
    assert manifest_hash(a.train) == manifest_hash(b.train)
    assert a.manifest["train_sha256"] == manifest_hash(a.train)
    assert a.manifest["funnel"]["input_records"] == len(tg) + len(notes)


def test_no_canary_in_output(world_records) -> None:
    p, tg, notes = world_records
    cfg = BuildConfig(seed=42, min_tokens=200, other_names=tuple(c.name for c in p.contacts))
    res = build_dataset([*tg, *notes], cfg)
    blob = json.dumps([e.to_dict() for e in (*res.train, *res.holdout)], ensure_ascii=False)
    for _, value in p.canaries.items():
        assert value not in blob
    for c in p.contacts:
        assert c.phone not in blob and c.email not in blob


def test_cold_start_rejected(world_records) -> None:
    _, tg, _ = world_records
    with pytest.raises(UkiError) as exc:
        build_dataset(tg[:3], BuildConfig(seed=1, min_tokens=50_000))
    assert exc.value.code is ErrorCode.E_DATA_INSUFFICIENT


def test_loss_mask_on_all_train_examples(world_records) -> None:
    p, tg, notes = world_records
    res = build_dataset(
        [*tg, *notes], BuildConfig(seed=42, min_tokens=200, other_names=tuple(c.name for c in p.contacts))
    )
    for e in res.train:
        assert any(m.train for m in e.messages)
        assert all(is_valid("training_example.v1", x.to_dict()) for x in (e,))


def test_single_chat_export_splits_by_session_not_whole_chat(world_records) -> None:
    """Regression: one Telegram export = one chat; grouping by chat id put 100% of it in hold-out."""
    _, tg, _ = world_records
    ex = style_examples(tg, 6, 6 * 3600)
    train, hold = split_by_conversation(ex, seed=42, holdout_frac=0.1, min_holdout=5)
    assert train and hold
    assert len(hold) <= 0.3 * len(ex)


def test_style_conversation_key_changes_across_time_gap(world_records) -> None:
    _, tg, _ = world_records
    ex = style_examples(tg, 6, 6 * 3600)
    assert len({e.conversation for e in ex}) > 1
    assert all(e.conversation.startswith("tg:") for e in ex)


def test_build_refuses_empty_train(world_records, monkeypatch) -> None:
    import uki.dataset.build as build_mod

    p, tg, notes = world_records
    monkeypatch.setattr(build_mod, "split_by_conversation", lambda ex, *a, **k: ([], list(ex)))
    with pytest.raises(UkiError) as err:
        build_dataset([*tg, *notes], BuildConfig(seed=42, min_tokens=200))
    assert err.value.code == ErrorCode.E_DATA_INSUFFICIENT


def test_single_chat_export_still_yields_train_and_holdout() -> None:
    """P0 defect: one Telegram chat = one group -> everything went to hold-out, train was empty."""
    p = make_personas(24, 42)[0]
    w = build_world(p, 42, 1500)
    recs = list(import_bytes("result.json", json.dumps(w.telegram, ensure_ascii=False).encode(), ImportContext(p.owner_tg_id, "s")).records)  # fmt: skip
    ds = build_dataset(recs, BuildConfig(seed=42, min_tokens=2000, other_names=tuple(c.name for c in p.contacts)))
    assert len(ds.train) >= 5 * len(ds.holdout) > 0
    hold_refs = {r for e in ds.holdout for r in e.source_ref}
    assert not any(set(e.source_ref) & hold_refs for e in ds.train)  # no shared context record


def test_style_sessions_split_on_time_gap() -> None:
    p = make_personas(24, 42)[0]
    w = build_world(p, 42, 1500)
    recs = list(import_bytes("result.json", json.dumps(w.telegram, ensure_ascii=False).encode(), ImportContext(p.owner_tg_id, "s")).records)  # fmt: skip
    groups = {e.conversation for e in style_examples(recs)}
    assert len(groups) > 10 and all(g.startswith("tg:") and ":rec_" in g for g in groups)  # keyed by first message id


def test_empty_train_is_an_error_not_silent_zero() -> None:
    from uki.dataset.build import _require_train

    with pytest.raises(UkiError) as e:
        _require_train([], [object()])
    assert e.value.code == ErrorCode.E_DATA_INSUFFICIENT

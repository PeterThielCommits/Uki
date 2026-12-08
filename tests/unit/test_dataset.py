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

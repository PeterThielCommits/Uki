import json

from uki.pii.validators import iban_ok, iin_ok, luhn_ok
from uki.synth.personas import make_personas
from uki.synth.world import build_world


def test_at_least_20_personas_covering_archetypes_and_langs() -> None:
    ps = make_personas(n=24, seed=42)
    assert len(ps) == 24
    assert {p.archetype for p in ps} == {"freelancer", "student", "privacy"}
    assert {p.lang_profile for p in ps} == {"ru", "kk", "mixed"}
    assert len({p.pid for p in ps}) == 24


def test_canaries_are_form_valid_and_unique() -> None:
    ps = make_personas(n=24, seed=42)
    for p in ps:
        assert luhn_ok(p.canaries.card)
        assert iin_ok(p.canaries.iin)
        assert iban_ok(p.canaries.iban)
    cards = [p.canaries.card for p in ps]
    assert len(set(cards)) == len(cards)


def test_world_is_deterministic() -> None:
    a = build_world(make_personas(n=3, seed=7)[0], seed=7, n_messages=120)
    b = build_world(make_personas(n=3, seed=7)[0], seed=7, n_messages=120)
    assert json.dumps(a.telegram, ensure_ascii=False) == json.dumps(b.telegram, ensure_ascii=False)


def test_world_labels_point_to_real_spans() -> None:
    p = make_personas(n=3, seed=1)[0]
    w = build_world(p, seed=1, n_messages=300)
    msgs = {m["id"]: m for m in w.telegram["messages"]}
    assert w.pii_labels, "expected planted PII"
    for lab in w.pii_labels:
        text = msgs[lab.message_id]["text_plain"]
        assert text[lab.start : lab.end] == lab.value


def test_world_has_user_and_other_messages_and_forwards() -> None:
    p = make_personas(n=3, seed=2)[1]
    w = build_world(p, seed=2, n_messages=200)
    froms = {m.get("from_id") for m in w.telegram["messages"] if m["type"] == "message"}
    assert p.owner_tg_id in froms and len(froms) >= 2
    assert any("forwarded_from" in m for m in w.telegram["messages"])
    assert any(m["type"] == "service" for m in w.telegram["messages"])


def test_world_has_notes_with_headings() -> None:
    w = build_world(make_personas(n=3, seed=3)[2], seed=3, n_messages=50)
    assert w.notes and all(n.text.startswith("# ") for n in w.notes)

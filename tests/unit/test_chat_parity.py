"""Telegram and WhatsApp exports of the same conversation must give the same training data (texts, roles, order).

Synthetic personas (uki.synth.world) rendered by uki.synth.whatsapp in the four formats real phones write.
"""

import json

import pytest

from uki.core.schema import is_valid
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.chat_stats import profile, profiles, quantile
from uki.dataset.style import style_examples
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.ingest.whatsapp import parse_whatsapp_text
from uki.lang.normalize import normalize_text
from uki.synth.personas import make_personas
from uki.synth.whatsapp import FORMATS, display_names, render
from uki.synth.world import build_world

PERSONAS = make_personas(n=24, seed=42)


def _world(i: int, n: int = 300):
    p = PERSONAS[i]
    return p, build_world(p, seed=42, n_messages=n)


def _tg(p, w):
    return import_bytes(
        "result.json", json.dumps(w.telegram, ensure_ascii=False).encode(), ImportContext(p.owner_tg_id, "tg")
    )


def _wa(p, w, fmt, raw_names=False):
    ex = render(w.telegram, p, fmt, raw_names=raw_names)
    res = import_bytes("chat.txt", ex.text.encode(), ImportContext(None, f"wa-{fmt}", (p.owner_name,)))
    return ex, res


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("i", [0, 3, 6, 10, 20])  # ru, kk, mixed personas; 10 and 20 have name collisions
def test_whatsapp_roundtrip_exact(fmt: str, i: int) -> None:
    p, w = _world(i)
    ex, res = _wa(p, w, fmt)
    assert res.issues == ()
    assert all(is_valid("record.v1", r.to_dict()) for r in res.records)
    got = [(r.text, r.author.role == "user", r.ts) for r in res.records]
    assert got == [(normalize_text(e.text), e.owner, e.ts) for e in ex.expected]


@pytest.mark.parametrize("fmt", FORMATS)
def test_noise_fully_dropped(fmt: str) -> None:
    p, w = _world(3, 600)
    ex = render(w.telegram, p, fmt)
    res, st = parse_whatsapp_text(ex.text, ImportContext(None, "u", (p.owner_name,)), Limits())
    assert st.system + st.media + st.deleted == ex.noise_lines
    assert st.edited > 0  # the synthetic export does carry edited markers, and they were cut
    assert not any("<" in r.text and ">" in r.text for r in res.records)


@pytest.mark.parametrize("fmt", FORMATS)
def test_parity_with_telegram(fmt: str) -> None:
    """Same texts and roles in the same order; the only Telegram-only signal is the forward flag."""
    p, w = _world(0)
    tg = _tg(p, w).records
    _, wa = _wa(p, w, fmt)
    assert [(r.text, r.author.role) for r in wa.records] == [(r.text, r.author.role) for r in tg]
    assert [r.lang for r in wa.records] == [r.lang for r in tg]


def test_style_examples_match_up_to_forwards() -> None:
    """WhatsApp cannot mark forwards, so the owner's forwarded posts become targets; everything else is identical."""
    p, w = _world(0, 600)
    tg_ex = style_examples(_tg(p, w).records)
    wa_ex = style_examples(_wa(p, w, "android_ru")[1].records)
    forwarded = {m["text_plain"] for m in w.telegram["messages"] if "forwarded_from" in m and m.get("text_plain")}
    extra = [e for e in wa_ex if e.messages[-1].content in forwarded]
    assert len(wa_ex) - len(extra) == len(tg_ex)
    assert [e.messages for e in wa_ex if e not in extra] == [e.messages for e in tg_ex]
    assert all(e.conversation.startswith("wa:") for e in wa_ex)
    assert all(e.conversation.startswith("tg:") for e in tg_ex)


def test_name_collision_is_the_known_whatsapp_limit() -> None:
    """Persona p06's contact has the owner's own name: with raw names an export cannot tell them apart, so the
    contact's messages are taken as the owner's. The renderer's default (unsaved contact shown by phone) avoids it."""
    i = next(k for k, p in enumerate(PERSONAS) if p.owner_name in {c.name for c in p.contacts})
    p, w = _world(i)
    assert display_names(p)[p.owner_tg_id] == p.owner_name
    ex, res = _wa(p, w, "android_ru", raw_names=True)
    wrong = sum((r.author.role == "user") != e.owner for r, e in zip(res.records, ex.expected, strict=True))
    assert wrong > 0
    ex, res = _wa(p, w, "android_ru")
    assert all((r.author.role == "user") == e.owner for r, e in zip(res.records, ex.expected, strict=True))


def test_build_dataset_on_whatsapp_and_both_messengers() -> None:
    p, w = _world(0, 800)
    names = tuple(c.name for c in p.contacts)
    wa = list(_wa(p, w, "ios_ru")[1].records)
    ds = build_dataset(wa, BuildConfig(seed=42, min_tokens=500, other_names=names))
    assert ds.train and ds.holdout
    conv = {e.source_ref for e in ds.train} & {e.source_ref for e in ds.holdout}
    assert not conv  # no example both trained and held out
    both = build_dataset([*_tg(p, w).records, *wa], BuildConfig(seed=42, min_tokens=500, other_names=names))
    funnel = both.manifest["funnel"]
    assert funnel["drop_exact_dup"] > 0  # the same chat imported from both messengers is deduplicated before the split
    assert not {e.id for e in both.train} & {e.id for e in both.holdout}


def test_chat_profile_counts() -> None:
    p, w = _world(6, 500)
    tg, wa = _tg(p, w).records, _wa(p, w, "android_en_us")[1].records
    prof = profiles([*tg, *wa])
    assert set(prof) == {"telegram", "whatsapp", "all"}
    t, a = prof["telegram"], prof["all"]
    assert t.messages == len(tg) and a.messages == len(tg) + len(wa)
    assert t.owner_messages == sum(r.author.role == "user" for r in tg)
    assert sum(t.by_hour) == t.messages and sum(t.by_weekday) == t.messages
    assert sum(t.lang.values()) == t.messages and sum(t.script.values()) == t.messages
    assert t.style_examples == len(style_examples(tg))
    assert 0 < t.owner_share < 1 and t.chars_p50 <= t.chars_p90
    assert t.reply_latency_s_p50 is not None and t.reply_latency_s_p50 > 0
    assert t.authors == 1 + len(p.contacts)
    assert a.chats == 2
    d = t.to_dict()
    assert json.loads(json.dumps(d)) == d  # JSON-safe aggregates
    blob = json.dumps(prof["all"].to_dict(), ensure_ascii=False)
    assert p.owner_name not in blob and all(c.name not in blob for c in p.contacts)  # numbers only (I-2)


def test_chat_profile_edge_cases() -> None:
    assert profile([]).messages == 0
    notes = import_bytes("n.md", "# Заметка\nтекст".encode(), ImportContext("u", "n")).records
    assert profile(notes).messages == 0  # documents are not chats
    assert profile(notes, "whatsapp").source == "whatsapp"
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert quantile([5.0], 0.9) == 5.0
    with pytest.raises(ValueError):
        quantile([], 0.5)
    with pytest.raises(ValueError):
        quantile([1.0], 1.5)

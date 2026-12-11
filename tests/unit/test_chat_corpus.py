"""Clean-corpus rules for the lab (uki.lab.chat_corpus): every rule fires on its own, threads, messenger rendering."""

import json

import pytest

from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.chat_corpus import (
    OWNER_ID,
    OWNER_NAME,
    REASONS,
    as_telegram,
    as_whatsapp,
    audit,
    reasons,
    threads,
    tree_bucket,
)
from uki.synth.whatsapp import FORMATS

GOOD = "Привет! Расскажи, пожалуйста, как устроен фотосинтез у растений."


def _row(mid: str, text: str = GOOD, parent: str | None = None, role: str = "prompter", **kw):
    labels = {k: {"value": v, "count": 3} for k, v in kw.pop("labels", {}).items()}
    base = {"message_id": mid, "parent_id": parent, "message_tree_id": "t1", "text": text, "role": role, "lang": "ru",
            "review_result": True, "deleted": False, "tree_state": "ready_for_export", "labels": labels,
            "detoxify": {"toxicity": 0.01}, "rank": None, "created_date": "2023-02-05T22:44:05.434674+00:00"}  # fmt: skip
    return {**base, **kw}


def test_clean_row_has_no_reasons() -> None:
    assert reasons(_row("a")) == []


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"deleted": True}, "deleted"),
        ({"review_result": None}, "not_reviewed"),
        ({"review_result": False}, "review_rejected"),
        ({"tree_state": "halted_by_moderator"}, "tree_rejected"),
        ({"labels": {"spam": 0.6}}, "spam"),
        ({"labels": {"fails_task": 0.5}}, "fails_task"),
        ({"labels": {"lang_mismatch": 0.7}}, "lang_mismatch"),
        ({"labels": {"hate_speech": 0.5}}, "unsafe"),
        ({"labels": {"toxicity": 0.5}}, "toxic"),
        ({"detoxify": {"toxicity": 0.9}}, "toxic"),
        ({"labels": {"pii": 0.25}}, "pii_label"),
        ({"labels": {"quality": 0.2}}, "low_quality"),
        ({"text": "Hello, how are you doing today, my good friend?"}, "langid_not_ru"),
        ({"text": "мой пароль: Qwerty!2024secret"}, "pii_detected"),
        ({"text": "я"}, "length"),
        ({"text": "а" * 4001}, "length"),
    ],
)
def test_each_rule_fires(kw: dict, reason: str) -> None:
    assert reason in reasons(_row("a", **kw))
    assert reason in REASONS


def test_thresholds_are_inclusive_and_absent_labels_pass() -> None:
    assert reasons(_row("a", labels={"spam": 0.49, "quality": 0.25, "pii": 0.24})) == []
    assert reasons(_row("a", labels={}, detoxify=None)) == []


def test_audit_duplicates_and_language_filter() -> None:
    rows = [_row("a"), _row("b", text=GOOD.upper() + "!!"), _row("c", lang="en"), _row("d", deleted=True, text=GOOD)]
    a = audit(rows)
    assert a.reasons["a"] == [] and a.reasons["b"] == ["duplicate"] and "c" not in a.reasons
    assert a.reasons["d"] == ["deleted"]  # a rejected copy does not mark later copies as duplicates
    assert a.clean == frozenset({"a"})


def test_threads_follow_best_rank_and_allowed() -> None:
    rows = [_row("p"), _row("a1", "Ответ один, подробный и вежливый.", "p", "assistant", rank=1),
            _row("a0", "Ответ ноль, лучший по рейтингу.", "p", "assistant", rank=0),
            _row("q", "А можно подробнее про хлорофилл?", "a0")]  # fmt: skip
    (th,) = threads(rows, [r["message_id"] for r in rows])
    assert [r["message_id"] for r in th] == ["p", "a0", "q"]
    (th,) = threads(rows, ["p", "a1", "q"])  # a0 not allowed -> the path takes a1 and stops (q hangs under a0)
    assert [r["message_id"] for r in th] == ["p", "a1"]
    assert threads(rows, ["p"]) == []  # a lone prompt is not a conversation


def test_tree_bucket_deterministic_and_seeded() -> None:
    assert tree_bucket("t1", 42) == tree_bucket("t1", 42)
    assert tree_bucket("t1", 42) != tree_bucket("t1", 43)
    assert 0 <= tree_bucket("x", 1) < 1


def _thread():
    return [_row("p"), _row("a", "Строка один.\nСтрока два: с двоеточием.\n```\ncode()\n```", "p", "assistant"),
            _row("q", "Спасибо!", "a")]  # fmt: skip


def test_rendered_telegram_and_whatsapp_import_identically() -> None:
    th = _thread()
    tg = import_bytes(
        "result.json", json.dumps(as_telegram([th]), ensure_ascii=False).encode(), ImportContext(OWNER_ID, "t")
    )
    want = [(r.text, r.author.role) for r in tg.records]
    assert [w[1] for w in want] == ["other", "user", "other"]
    for fmt in FORMATS:
        wa = import_bytes("c.txt", as_whatsapp(th, fmt).encode(), ImportContext(None, "w", (OWNER_NAME,)))
        assert [(r.text, r.author.role) for r in wa.records] == want
        assert wa.issues == ()
    stamps = [r.ts for r in tg.records]
    assert stamps == sorted(stamps) and len(set(stamps)) == 3  # one session, minutes apart

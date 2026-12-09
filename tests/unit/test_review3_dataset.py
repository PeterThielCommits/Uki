"""Review-3 regressions for the dataset builder: split sizing, knowledge leakage, near-dup, style roles."""

import json
from collections import Counter

import pytest

import uki.dataset.build as build
from uki.dataset.build import BuildConfig, _dedup, _scrub_example
from uki.dataset.dedup import near_duplicates
from uki.dataset.knowledge import extract_knowledge
from uki.dataset.split import _bucket, split_by_conversation
from uki.dataset.style import style_examples
from uki.dataset.types import Example, Msg
from uki.ingest.base import ImportContext
from uki.ingest.limits import Limits
from uki.ingest.telegram import parse_telegram
from uki.ingest.text import parse_text
from uki.pii.scrub import ScrubContext, ScrubResult


def _ex(conv: str, n: int) -> Example:
    msgs = (Msg("user", f"q{conv}{n}", False), Msg("assistant", f"a{conv}{n}", True))
    return Example("style", "ru", msgs, (f"rec_{conv}_{n}",), conversation=conv)


def test_huge_first_group_does_not_swallow_holdout() -> None:
    convs = [f"tg:1:s{i}" for i in range(21)]
    big = min(convs, key=lambda c: _bucket(c, 42))
    examples = [_ex(big, n) for n in range(300)] + [_ex(c, 0) for c in convs if c != big]
    train, hold = split_by_conversation(examples, 42, holdout_frac=0.1, min_holdout=5)
    assert len(hold) <= 2 * 32 and len(train) >= 300
    assert all(e.conversation != big for e in hold)


def test_all_groups_oversized_falls_back_to_smallest() -> None:
    examples = [_ex("a", n) for n in range(100)] + [_ex("b", n) for n in range(60)] + [_ex("c", n) for n in range(80)]
    train, hold = split_by_conversation(examples, 1, holdout_frac=0.05, min_holdout=5)
    assert {e.conversation for e in hold} == {"b"} and len(train) == 180


def test_same_definition_in_two_documents_is_deduplicated() -> None:
    defs = [f"- **Термин{i}** — это определение номер {i} для экзамена по биологии." for i in range(40)]
    r1 = parse_text(("# Биология\n\n" + "\n".join(defs)).encode(), ImportContext("u", "file:///bio.md"), "md")
    r2 = parse_text(("Биология\nЛекция 3\n" + "\n".join(defs)).encode(), ImportContext("u", "file:///b.txt"), "txt")
    funnel: Counter[str] = Counter()
    uniq = _dedup(extract_knowledge([*r1.records, *r2.records]), BuildConfig(), funnel)
    assert len(uniq) == 40 and funnel["drop_knowledge_dup"] == 40
    answers = [e.messages[-1].content for e in uniq]
    assert len(set(answers)) == len(answers)


def test_emoji_and_punctuation_only_texts_are_not_all_duplicates() -> None:
    texts = ["😂", "🙏", "👍🔥", "?!", ")))", "...", "🤬🤬🤬"]
    assert near_duplicates(texts) == set()
    assert near_duplicates(["😂😂", "😂😂"]) == {1}


def _tg(msgs: list[dict]) -> list:
    blob = json.dumps({"id": 7, "messages": msgs}).encode()
    return list(parse_telegram(blob, ImportContext("user1", "f"), Limits()).records)


def test_owner_context_turns_are_untrained_assistant_turns() -> None:
    recs = _tg([
        {"id": 1, "type": "message", "from_id": "user2", "date_unixtime": "1700000000", "text": "Как дела?"},
        {"id": 2, "type": "message", "from_id": "user1", "date_unixtime": "1700000060", "text": "Норм, ты как?"},
        {"id": 3, "type": "message", "from_id": "user1", "date_unixtime": "1700000120", "text": "Завтра встречаемся?"},
    ])  # fmt: skip
    last = style_examples(recs)[-1]
    assert [(m.role, m.train) for m in last.messages] == [("user", False), ("assistant", False), ("assistant", True)]


def test_owner_context_turns_are_scrubbed_with_the_user_context(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    real = build.scrub

    def spy(text: str, ctx: ScrubContext) -> ScrubResult:
        seen.append(ctx.author_role)
        return real(text, ctx)

    monkeypatch.setattr(build, "scrub", spy)
    msgs = (Msg("assistant", "мой", False), Msg("user", "чужой", False), Msg("assistant", "я", True))
    _scrub_example(Example("style", "ru", msgs, ()), ScrubContext("user", salt=b"s"), ScrubContext("other", salt=b"s"))
    assert seen == ["user", "other", "user"]

"""A real Telegram Desktop export, as users actually hand it over (found on a real export, 2026-12-11):

- the file is cut off mid-way (interrupted export / partial upload): `json.loads` fails and every chat was lost;
- a chat lists the same message twice;
- a full export names its owner in `personal_information`, but the device was not told who "I" am;
- the richest texts are long posts that Telegram splits at 4096 characters: all of them were dropped by the
  dataset's length filter, so a night trained on almost nothing of the user's own writing;
- messages that are only a share link (with a private project id) were training targets;
- the attachments are PowerPoint decks, which were "unsupported".

The fixture mirrors the structure of that export; the texts are synthetic.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from uki.core.errors import ErrorCode
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.style import links_only, split_long, style_examples
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.telegram import export_owner, salvage_truncated

OWNER = 1000000001
_WORDS = ("школа", "команда", "прототип", "амбассадор", "партнёр", "проверка", "гипотеза", "встреча", "интервью",
          "сезон", "задание", "наставник", "отчёт", "пилот", "рубрика", "мастерская", "регистрация", "витрина",
          "буткемп", "продолжение", "ученик", "педагог", "директор", "стажёр", "исследование", "результат")  # fmt: skip


def _long_post(n: int) -> str:
    """n varied lines (~200 chars each), as distinct from each other as real prose: no near-duplicates."""
    import random

    rng = random.Random(n)  # noqa: S311
    lines = []
    for i in range(n):
        words = [rng.choice(_WORDS) for _ in range(24)]
        lines.append(f"{i}. " + " ".join(words).capitalize() + ".")
    return "\n".join(lines)


def _msg(mid: int, text: object, ts: int, **extra: object) -> dict[str, object]:
    return {"id": mid, "type": "message", "date": "2026-11-14T12:31:27", "date_unixtime": str(ts),
            "from": "owner_name", "from_id": f"user{OWNER}", "text": text, "text_entities": [], **extra}  # fmt: skip


def _chat_messages() -> list[dict[str, object]]:
    msgs: list[dict[str, object]] = [
        {"id": 1, "type": "service", "date": "2026-11-13T21:09:00", "date_unixtime": "1794586140", "actor": "g",
         "actor_id": f"user{OWNER}", "action": "create_group", "text": "", "text_entities": []},  # fmt: skip
        _msg(2, "Добрый вечер, давайте обсудим план на неделю", 1794586380),
        _msg(3, "Завтра созвон в семь, повестку пришлю утром", 1794642000),
        _msg(4, _long_post(30), 1794642687),  # > 4096 chars, like a real long post
        _msg(5, _long_post(12), 1794642687),
        _msg(6, [{"type": "link", "text": "https://share.example.kz/deck?project_id=00000000-1111-4222-8333-444444444444"}],
             1794654629),  # fmt: skip
        _msg(7, "", 1794655135, file="chats/chat_0001/files/deck.pptx", mime_type="application/x-pptx"),
    ]
    return msgs + msgs[1:]  # the export lists every message twice


def _export(chats: list[dict[str, object]] | None = None) -> dict[str, object]:
    return {
        "about": "Here is the data you requested.",
        "personal_information": {"user_id": OWNER, "first_name": "owner_name", "phone_number": "+7 777 000 00 00"},
        "contacts": {"about": "", "list": [{"first_name": "A", "phone_number": "+7 701 111 22 33"}]},
        "chats": {"about": "", "list": chats if chats is not None else [
            {"name": "Команда", "type": "private_group", "id": 2000000002, "messages": _chat_messages()},
            {"name": "Канал", "type": "public_channel", "id": 3000000003,
             "messages": [_msg(10, "Второй чат, первое сообщение", 1794700000),
                          _msg(11, [{"type": "plain", "text": "часть "}, {"type": "bold", "text": "жирная"}], 1794700100)]},
        ]},  # fmt: skip
    }


def _bytes(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8")


def _import(data: bytes, owner: str | None = None) -> tuple[list[str], Counter[str]]:
    res = import_bytes("result.json", data, ImportContext(owner, "inbox/x"))
    return [r.text for r in res.records], Counter(i.code.value for i in res.issues)


# --- truncated export ------------------------------------------------------------------------------------------


def test_complete_export_imports_each_message_once_and_finds_its_owner() -> None:
    texts, issues = _import(_bytes(_export()))
    assert issues == Counter()
    assert len(texts) == 7 and len(set(texts)) == 7  # chat 1: 5 texts once each (file-only skipped); chat 2: 2
    assert "часть жирная" in texts


def test_export_cut_inside_second_chat_keeps_the_first_chat_whole() -> None:
    data = _bytes(_export())
    cut = data.index("Второй чат".encode()) - 5  # inside the first message of the second chat
    texts, issues = _import(data[:cut])
    full, _ = _import(data)
    assert issues == Counter({"E_EXPORT_TRUNCATED": 1})
    assert texts == full[:5]  # chat 1 complete, nothing from the cut chat


def test_cut_inside_a_message_text_list_drops_that_message_instead_of_shortening_it() -> None:
    data = _bytes(_export())
    cut = data.index("жирная".encode())  # inside the 2nd text entity of message 11
    texts, issues = _import(data[:cut])
    assert issues["E_EXPORT_TRUNCATED"] == 1
    assert "часть " not in texts and "часть" not in texts
    assert texts[-1] == "Второй чат, первое сообщение"


def test_every_possible_cut_yields_only_complete_messages() -> None:
    """Property over all cut points of a small export: never a shortened or invented message."""
    data = _bytes(_export([{"name": "c", "type": "personal_chat", "id": 1, "messages": [
        _msg(1, "первое сообщение", 1794586380), _msg(2, [{"type": "plain", "text": "второе "}, {"type": "link", "text": "x.kz"}], 1794586390),
        _msg(3, "третье \" с кавычкой и \\ слэшем", 1794586400)]}]))  # fmt: skip
    full, _ = _import(data)
    assert len(full) == 3
    for cut in range(1, len(data)):  # every byte, including cuts inside a two-byte Cyrillic character
        texts, issues = _import(data[:cut])
        assert texts == full[: len(texts)], cut
        assert set(issues) <= {"E_EXPORT_TRUNCATED", "E_PARSE_FAILED", "E_OWNER_UNKNOWN"}, cut  # owner: not read yet


def test_cut_inside_a_multibyte_character_still_salvages() -> None:
    data = _bytes(_export())
    cut = data.index("Второй чат".encode()) + 1  # between the two bytes of "В"
    texts, issues = _import(data[:cut])
    assert issues == Counter({"E_EXPORT_TRUNCATED": 1}) and len(texts) == 5


def test_bytes_damaged_in_the_middle_are_not_salvaged() -> None:
    data = _bytes(_export())
    mid = data.index("Второй чат".encode())
    _, issues = _import(data[:mid] + b"\xff\xfe" + data[mid + 2 :])
    assert issues == Counter({"E_OWNER_UNKNOWN": 1})  # undecodable, so the owner could not even be read


def test_single_chat_export_cut_off_keeps_complete_messages() -> None:
    chat = {"name": "c", "type": "personal_chat", "id": 7, "messages": [_msg(1, "раз", 1794586380), _msg(2, "два", 1794586390)]}
    data = _bytes(chat)
    texts, issues = _import(data[: data.index("два".encode())], owner=f"user{OWNER}")
    assert texts == ["раз"] and issues == Counter({"E_EXPORT_TRUNCATED": 1})


@pytest.mark.parametrize(
    "text",
    [
        '{"chats": {"list": [{"messages": [}]}}',  # malformed, brackets mismatched
        '{"chats": {"list": [{"messages": [{"id": 1,,}]',  # bad syntax before the cut
        '{"chats": {"list": [',  # nothing complete yet
        "not json at all",
        '{"a": 1} trailing',
    ],
)
def test_malformed_files_are_not_repaired(text: str) -> None:
    assert salvage_truncated(text) is None
    _, issues = _import(text.encode(), owner="user1")
    assert issues == Counter({"E_PARSE_FAILED": 1})


def test_complete_file_is_not_salvaged() -> None:
    assert salvage_truncated(json.dumps(_export())) is None


def test_truncation_issue_carries_no_content() -> None:
    data = _bytes(_export())
    res = import_bytes("result.json", data[: len(data) // 2], ImportContext(None, "inbox/x"))
    issue = next(i for i in res.issues if i.code is ErrorCode.E_EXPORT_TRUNCATED)
    assert issue.index == -1 and ErrorCode.E_EXPORT_TRUNCATED.value == "E_EXPORT_TRUNCATED"


# --- owner -----------------------------------------------------------------------------------------------------


def test_owner_is_read_from_the_full_export() -> None:
    assert export_owner(_export()) == f"user{OWNER}"
    res = import_bytes("result.json", _bytes(_export()), ImportContext(None, "inbox/x"))
    assert res.records and {r.author.role for r in res.records} == {"user"}


def test_configured_owner_wins_over_the_export() -> None:
    res = import_bytes("result.json", _bytes(_export()), ImportContext("user1", "inbox/x"))
    assert {r.author.role for r in res.records} == {"other"}


@pytest.mark.parametrize("uid", [True, 0, -5, "1000000001", None, 1.5])
def test_owner_needs_a_positive_integer_id(uid: object) -> None:
    exp = _export()
    exp["personal_information"] = {"user_id": uid}
    assert export_owner(exp) is None
    _, issues = _import(_bytes(exp))
    assert issues == Counter({"E_OWNER_UNKNOWN": 1})


def test_single_chat_export_without_owner_is_still_owner_unknown() -> None:
    chat = {"name": "c", "type": "personal_chat", "id": 7, "messages": [_msg(1, "раз", 1794586380)]}
    assert _import(_bytes(chat)) == ([], Counter({"E_OWNER_UNKNOWN": 1}))
    assert _import(b"garbage") == ([], Counter({"E_OWNER_UNKNOWN": 1}))


# --- dataset on the real shape ---------------------------------------------------------------------------------


def _records() -> list:  # type: ignore[type-arg]
    return list(import_bytes("result.json", _bytes(_export()), ImportContext(None, "inbox/x")).records)


def test_long_posts_reach_training_instead_of_being_dropped() -> None:
    recs = _records()
    owner_chars = sum(len(r.text) for r in recs if len(r.text) > 1000)
    old = build_dataset(recs, BuildConfig(min_tokens=1, min_holdout=1, max_target_chars=None))
    new = build_dataset(recs, BuildConfig(min_tokens=1, min_holdout=1, max_target_chars=600))
    assert old.manifest["funnel"].get("drop_length", 0) >= 1  # whole messages: the > 4000-char post is gone
    assert new.manifest["funnel"].get("drop_length", 0) == 0
    trained = sum(len(m.content) for e in (*new.train, *new.holdout) for m in e.messages if m.train)
    assert trained >= 0.9 * owner_chars
    assert all(len(m.content) <= 600 for e in (*new.train, *new.holdout) for m in e.messages if m.train)


def test_continuation_pieces_share_their_source_and_conversation() -> None:
    ex = style_examples(_records(), max_target_chars=600)
    long_ref = max(Counter(e.source_ref[-1] for e in ex).items(), key=lambda kv: kv[1])[0]
    pieces = [e for e in ex if e.source_ref[-1] == long_ref]
    assert len(pieces) >= 7 and len({e.conversation for e in pieces}) == 1
    for prev, cur in zip(pieces[1:], pieces[2:], strict=False):  # each continuation is primed by the piece before
        assert cur.messages[0].content == prev.messages[-1].content and not cur.messages[0].train


def test_link_only_messages_are_not_targets() -> None:
    ex = style_examples(_records(), max_target_chars=600)
    assert not any("share.example" in m.content for e in ex for m in e.messages if m.train)
    assert links_only("https://a.kz/x?id=1 https://b.kz") and links_only("www.site.kz/a.")
    assert not links_only("смотри https://a.kz") and not links_only("просто текст")


@pytest.mark.parametrize("max_chars", [64, 100, 600, 1200])
def test_split_long_keeps_every_word_in_order_and_respects_the_limit(max_chars: int) -> None:
    text = _long_post(8) + "\n\n" + "слово" * 200 + "\nкороткая строка. Вторая фраза! " + "ещё " * 80
    pieces = split_long(text, max_chars)
    assert all(0 < len(p) <= max_chars for p in pieces)
    assert "".join("".join(pieces).split()) == "".join(text.split())


def test_split_long_leaves_short_text_whole() -> None:
    assert split_long("коротко", 100) == ["коротко"]


def test_long_context_is_trimmed_not_the_reply_dropped() -> None:
    recs = _records()
    res = build_dataset(recs, BuildConfig(min_tokens=1, min_holdout=1, max_target_chars=None, window=6))
    assert res.manifest["funnel"]["after_pii_scrub"] >= 1
    for e in (*res.train, *res.holdout):
        assert sum(len(m.content) for m in e.messages) <= 4000 and e.messages[-1].train


# --- answers must not break off (found after the first real night: answers ended right after "...:") -----------


def test_stopping_is_taught_where_a_thought_ends_not_where_a_piece_ends() -> None:
    from uki.dataset.style import unfinished

    recs = _records()
    long_rec = max(recs, key=lambda r: len(r.text))
    listy = long_rec.text.replace("\n3. ", "\nЭтапы:\n3. ")  # a list-opening line in the middle of the post
    from dataclasses import replace as dc_replace

    recs = [dc_replace(r, text=listy) if r.id == long_rec.id else r for r in recs]
    pieces = [e for e in style_examples(recs, max_target_chars=150) if e.source_ref[-1] == long_rec.id]
    assert len(pieces) > 3
    for e in pieces:
        assert bool(e.quality.get("open_end")) is unfinished(e.messages[-1].content)
    assert any(not e.quality.get("open_end") for e in pieces[:-1])  # a finished sentence mid-post may teach stopping
    assert not pieces[-1].quality.get("open_end")


def test_open_end_example_has_no_end_marker_in_ids_or_labels() -> None:
    from uki.dataset.types import Example, Msg
    from uki.train.masking import IGNORE, ChatTemplate, encode_example

    enc = lambda s: [ord(c) for c in s]  # noqa: E731 - one id per character keeps the check exact
    tpl = ChatTemplate()
    msgs = (Msg("assistant", "начало", False), Msg("assistant", "Роли", True))
    closed = encode_example(Example("style", "ru", msgs, ("a",)), enc, tpl, 512)
    opened = encode_example(Example("style", "ru", msgs, ("a",)).with_quality(open_end=True), enc, tpl, 512)
    assert closed is not None and opened is not None
    trained = lambda row: "".join(chr(i) for i, y in zip(*row, strict=True) if y != IGNORE)  # noqa: E731
    assert trained(closed) == "Роли<|im_end|>" and trained(opened) == "Роли"
    assert not "".join(map(chr, opened[0])).endswith("<|im_end|>")
    assert "".join(map(chr, opened[0])).count("<|im_end|>") == 1  # the context turn still closes


def test_open_end_survives_the_night_files_and_the_schema() -> None:
    from dataclasses import replace as dc_replace

    from uki.core.schema import is_valid
    from uki.runtime import nightio

    recs = _records()
    long_rec = max(recs, key=lambda r: len(r.text))
    recs = [dc_replace(r, text=r.text + "\nЭтапы:") if r.id == long_rec.id else r for r in recs]
    e = style_examples(recs, max_target_chars=600)
    e0 = next(x for x in e if x.quality.get("open_end"))
    assert nightio.example_from(nightio.example_row(e0)).quality["open_end"] is True
    assert is_valid("training_example.v1", e0.to_dict())


def test_a_line_that_opens_a_list_stays_with_the_list() -> None:
    body = "\n".join(["Первая строка программы сезона.", "Вторая строка программы сезона.", "Третья строка."])
    text = body + "\nЭтапы:\nсбор пожеланий участников клуба;\nчерновик;\nразбор."
    assert len(body) + len("\nЭтапы:") <= 100  # without the rule the first piece would end on "Этапы:"
    pieces = split_long(text, 100)
    assert pieces[0] == body and pieces[1].startswith("Этапы:\nсбор пожеланий")
    assert not any(p.rstrip().endswith(":") for p in pieces)
    assert "".join("".join(pieces).split()) == "".join(text.split())


def test_a_heading_too_long_to_carry_is_left_in_place() -> None:
    head = "Очень длинный заголовок списка " * 3 + ":"
    pieces = split_long("Короткая строка.\n" + head + "\n" + "пункт " * 20, len(head) + 5)
    assert "".join("".join(pieces).split()) == "".join(("Короткая строка.\n" + head + "\n" + "пункт " * 20).split())
    assert all(len(p) <= len(head) + 5 for p in pieces)


@pytest.mark.parametrize(
    ("text", "open_"),
    [
        ("Ок, тогда до завтра", False),  # a short chat reply without a full stop is a finished reply
        ("Этапы:", True),
        ("Например, можно сделать так,", True),
        ("Кабинет для клубов, который позволяет нас " * 10, True),  # long and cut mid-word
        ("Длинный текст, который закончен как положено. " * 10, False),
        ("Цитата в конце «как в посте»", False),
    ],
)
def test_unfinished_messages_do_not_teach_stopping(text: str, open_: bool) -> None:
    from uki.dataset.style import unfinished

    assert unfinished(text.strip()) is open_


def test_a_cut_off_message_trains_no_end_of_turn() -> None:
    recs = _records()
    cut = next(r for r in recs if len(r.text) > 4000)
    from dataclasses import replace as dc_replace

    recs = [dc_replace(r, text=r.text[:-7].rstrip(" .")) if r.id == cut.id else r for r in recs]  # ends mid-word now
    pieces = [e for e in style_examples(recs, max_target_chars=600) if e.source_ref[-1] == cut.id]
    assert pieces and pieces[-1].quality.get("open_end")  # the cut-off end never teaches stopping


def test_slide_titles_and_taglines_are_not_knowledge() -> None:
    from tests.unit.test_pptx_rag_probes import _deck, _slide, _sp
    from uki.dataset.knowledge import extract_knowledge
    from uki.ingest.pptx import parse_pptx  # noqa: F401 - the deck below goes through the real parser

    deck = _deck([_slide(_sp("Раздел 1 · Пилот — запуск в двух клубах города", "title"),
                         _sp("Разминка — два вводных занятия по 45 минут для участников клуба"),
                         _sp("Север, юг — роль клуба"))])  # fmt: skip
    rec = import_bytes("d.pptx", deck, ImportContext(None, "inbox/d")).records[0]
    answers = [e.messages[-1].content for e in extract_knowledge([rec])]
    assert answers == ["Разминка — два вводных занятия по 45 минут для участников клуба."]

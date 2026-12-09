"""Review-3 regressions: RAG query normalization, chunk overlap progress, ChatML masking, Telegram issue index."""

import json
import unicodedata

from uki.core.errors import ErrorCode
from uki.dataset.types import Example, Msg
from uki.ingest.base import ImportContext, make_record
from uki.ingest.limits import Limits
from uki.ingest.telegram import parse_telegram
from uki.rag.chunk import chunk_record
from uki.rag.index import RagIndex, kk_fold
from uki.train.masking import IGNORE, ChatTemplate, encode_example


def _rec(text: str):  # type: ignore[no-untyped-def]
    ctx = ImportContext("u", "f")
    return make_record(source_type="md", ctx=ctx, loc={"doc": 0}, text=text, ts="2026-01-01T00:00:00Z", role="user")


def test_nfd_query_finds_nfc_text() -> None:
    with RagIndex() as idx:
        idx.add_record(_rec("Йогурт и ёлочные игрушки купить в субботу."))
        for q in ("йогурт", "ёлочные"):
            assert len(idx.search(unicodedata.normalize("NFD", q))) == 1


def test_yo_and_ye_match_both_ways() -> None:
    with RagIndex() as idx:
        idx.add_record(_rec("Ёлочные игрушки и всё остальное."))
        idx.add_record(_rec("Купить елочные шары."))
        assert len(idx.search("елочные")) == 2
        assert len(idx.search("ЁЛОЧНЫЕ")) == 2
    assert kk_fold("Ёё") == "ее"


def test_high_overlap_with_line_snapping_still_progresses() -> None:
    text = "\n".join(" ".join(f"w{line}_{i}" for i in range(220)) for line in range(14))  # 3080 words
    chunks = chunk_record(_rec(text), max_tokens=300, overlap=0.75)
    words = sum(len(c.text.split()) for c in chunks)
    assert words <= 5 * 3080  # 1 / (1 - overlap) = 4x plus snapping slack; was 17x
    starts = [c.start for c in chunks]
    assert starts == sorted(set(starts))


def _enc(s: str) -> list[int]:
    return [ord(c) for c in s]


def test_trained_middle_turn_keeps_chatml_newline() -> None:
    msgs = (
        Msg("user", "q1", False),
        Msg("assistant", "a1", True),
        Msg("user", "q2", False),
        Msg("assistant", "a2", True),
    )
    ids, labels = encode_example(Example("style", "ru", msgs, ()), _enc, ChatTemplate(), 10_000)  # type: ignore[misc]
    expected = "".join(f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in msgs)[:-1]
    assert "".join(map(chr, ids)) == expected
    trained = "".join(chr(t) for t, y in zip(ids, labels, strict=True) if y != IGNORE)
    assert trained == "a1<|im_end|>a2<|im_end|>"


def test_telegram_issue_index_counts_messages_of_previous_chats() -> None:
    ok = {"type": "message", "from_id": "user2", "date_unixtime": "1700000000", "text": "hi"}
    chat1 = {"id": 1, "messages": [{**ok, "id": 1}, {"id": 2, "type": "service"}, {**ok, "id": 3}]}
    chat2 = {"id": 2, "messages": [{**ok, "id": 1}, {**ok, "id": 2, "date_unixtime": "9" * 30}]}
    blob = json.dumps({"chats": {"list": [chat1, chat2]}}).encode()
    res = parse_telegram(blob, ImportContext("user1", "f"), Limits())
    assert [(i.code, i.index) for i in res.issues] == [(ErrorCode.E_PARSE_FAILED, 4)]

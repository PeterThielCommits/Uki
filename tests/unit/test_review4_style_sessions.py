"""Review 4: a style session's split key must not change when older history is imported later."""

from uki.core.types import Author, Lang, Record, Source
from uki.dataset.style import style_examples

DAY = 86400


def _rec(i: int, t_s: int, role: str = "user") -> Record:
    ts = f"2026-01-{1 + t_s // DAY:02d}T{(t_s % DAY) // 3600:02d}:00:00Z"
    return Record(id=f"rec_{i:016x}", source=Source("telegram", "u", {"chat": 7, "message": i}),
                  author=Author(role="user" if role == "user" else "other", id_hash=None), ts=ts,
                  lang=Lang("ru", "cyrl"), text=f"сообщение {i}")  # fmt: skip


def _history(start: int, days: list[int]) -> list[Record]:
    out = []
    for k, d in enumerate(days):
        out += [_rec(start + 2 * k, d * DAY, "other"), _rec(start + 2 * k + 1, d * DAY + 60, "user")]
    return out


def test_session_keys_survive_older_history_arriving_later() -> None:
    recent = _history(100, [10, 12, 14])
    before = {e.source_ref[-1]: e.conversation for e in style_examples(recent)}
    older = _history(0, [1, 3, 5])  # the user imports an older export afterwards
    after = {e.source_ref[-1]: e.conversation for e in style_examples(older + recent)}
    assert before and all(after[r] == c for r, c in before.items())


def test_distinct_sessions_have_distinct_keys() -> None:
    keys = {e.conversation for e in style_examples(_history(0, [1, 5, 9]))}
    assert len(keys) == 3

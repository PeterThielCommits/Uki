"""Lab replay pack: never contains the Guard's eval passages (any language) or JSON prompts; valid training rows."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")

from uki.core.schema import is_valid  # noqa: E402
from uki.lab.night_model import JSON_PROMPTS  # noqa: E402
from uki.lab.replay_pack import build_pack, write_pack  # noqa: E402
from uki.runtime import nightio  # noqa: E402

ROWS = {lang: [{"link": f"l{i}", "flores_passage": f"{lang} passage number {i} " * 20} for i in range(30)]
        for lang in ("ru", "kk")}  # fmt: skip


def test_eval_links_are_excluded_in_every_language_and_rows_are_valid(tmp_path: Path) -> None:
    banned = {f"l{i}" for i in range(0, 30, 2)}
    pack = build_pack(ROWS, banned, n_text=10, n_json=12, seed=1)
    links = [e.source_ref[0].split(":")[2] for e in pack if e.source_ref[0].startswith("belebele")]
    assert len(links) == 20 and not set(links) & banned
    assert all(e.kind == "replay" for e in pack)
    jsons = [e for e in pack if e.source_ref[0].startswith("json")]
    assert len(jsons) == 12 and not {e.messages[0].content for e in jsons} & set(JSON_PROMPTS)
    rows = nightio.read_jsonl(write_pack(tmp_path / "p.jsonl", pack))
    assert all(is_valid("training_example.v1", nightio.example_from(r).to_dict()) for r in rows)
    assert all(len(e.messages[1].content) <= 220 for e in pack if e.source_ref[0].startswith("belebele"))


def test_pack_is_deterministic_and_bounded_by_available_rows() -> None:
    assert build_pack(ROWS, set(), 5, 4, seed=3) == build_pack(ROWS, set(), 5, 4, seed=3)
    assert len([e for e in build_pack(ROWS, {f"l{i}" for i in range(28)}, 10, 0, seed=3)]) == 4


def test_texts_the_night_pii_gate_would_stop_are_left_out() -> None:
    """C72: the pack goes through the same gate as the night's data, so a public text never aborts the night."""
    rows = {"ru": [{"link": "l0", "flores_passage": "Пишите на ivan.petrov@example.com или звоните +7 701 123 45 67."},
                   *({"link": f"l{i}", "flores_passage": f"обычный текст номер {i} " * 10} for i in range(1, 6))]}  # fmt: skip
    pack = build_pack(rows, set(), n_text=6, n_json=4, seed=1)
    links = {e.source_ref[0].split(":")[2] for e in pack if e.source_ref[0].startswith("belebele")}
    assert links == {f"l{i}" for i in range(1, 6)}
    nightio.pii_gate(m.content for e in pack for m in e.messages)  # does not raise

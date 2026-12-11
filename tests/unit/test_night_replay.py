"""Replay in the night dataset (ADR-0023): general examples mixed into train only, against forgetting.

W3 showed that 20% replay turns the general-NLL cost of a LoRA night from +4.96% into −4.73%; the real-model night
(ADR-0020) rolled back on forgetting without it. Evals C70–C72 in docs/ml/evals/S2-runtime.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_night_pipeline import BASE, KEY, LORA, _cfg, _deps, persona_inbox  # noqa: F401 - fixture
from uki.core.errors import ErrorCode
from uki.dataset.types import Example, Msg
from uki.runtime import nightio as io
from uki.runtime.adapters import AdapterStore
from uki.runtime.pipeline import NightConfig, run_night


def _pack(path: Path, n: int, text: str = "Алматы — крупнейший город Казахстана, он расположен у подножия гор.") -> Path:
    rows = [io.example_row(Example("replay", "ru", (Msg("user", "Продолжи текст.", False),
                                                    Msg("assistant", f"{text} ({i})", True)), (f"pack:{i}",)))
            for i in range(n)]  # fmt: skip
    io.write_jsonl(path, rows)
    return path


def _capture(seen: dict[str, Any], root: Path):  # noqa: ANN202
    def hook(phase: str) -> None:
        if phase == "PLAN":
            seen["train"] = io.read_jsonl(root / "work" / "train.jsonl")
            seen["hold"] = io.read_jsonl(root / "work" / "holdout.jsonl")

    return hook


def test_replay_goes_into_train_only_at_the_configured_share(tmp_path: Path, persona_inbox) -> None:  # noqa: F811
    p, inbox = persona_inbox
    pack = _pack(tmp_path / "pack.jsonl", 500)
    root, seen = tmp_path / "dev", {}
    rep = run_night(_cfg(root, p, replay_path=pack, replay_share=0.2), _deps(inbox, on_phase=_capture(seen, root)), "n1")
    personal = [r for r in seen["train"] if r["kind"] != "replay"]
    replay = [r for r in seen["train"] if r["kind"] == "replay"]
    assert rep["counts"]["replay_examples"] == len(replay) == round(0.2 * len(personal) / 0.8)
    assert not any(r["kind"] == "replay" for r in seen["hold"])
    assert rep["counts"]["train_examples"] == len(personal)


def test_replay_changes_the_adapters_dataset_hash_and_is_deterministic(tmp_path: Path, persona_inbox) -> None:  # noqa: F811
    p, inbox = persona_inbox
    pack = _pack(tmp_path / "pack.jsonl", 500)
    hashes = []
    for name, share in (("a", 0.0), ("b", 0.2), ("c", 0.2)):
        run_night(_cfg(tmp_path / name, p, replay_path=pack if share else None, replay_share=share), _deps(inbox), "n1")
        hdr, _ = AdapterStore(tmp_path / name / "adapters", KEY, BASE, LORA).load("ad-n1")
        hashes.append((hdr.train.dataset_manifest_hash, hdr.train.config_hash))
    assert hashes[0] != hashes[1] and hashes[1] == hashes[2]


def test_a_replay_pack_with_a_secret_stops_the_night_before_training(tmp_path: Path, persona_inbox) -> None:  # noqa: F811
    p, inbox = persona_inbox
    pack = _pack(tmp_path / "pack.jsonl", 50, "Пароль от почты: qwerty12345, код 4821")
    rep = run_night(_cfg(tmp_path / "d", p, replay_path=pack, replay_share=0.5), _deps(inbox), "n1")
    assert rep["abort_reason"] == ErrorCode.E_PII_GATE_FAILED.value and "TRAIN" not in rep["completed"]


def test_a_broken_or_empty_pack_is_a_closed_error(tmp_path: Path, persona_inbox) -> None:  # noqa: F811
    p, inbox = persona_inbox
    (tmp_path / "bad.jsonl").write_text("{not json\n")
    (tmp_path / "empty.jsonl").write_text("")
    for name in ("bad.jsonl", "empty.jsonl", "missing.jsonl"):
        rep = run_night(_cfg(tmp_path / f"dev-{name}", p, replay_path=tmp_path / name, replay_share=0.2), _deps(inbox), "n1")
        assert rep["abort_reason"] == ErrorCode.E_DATASET_INVALID.value


@pytest.mark.parametrize("share", [-0.1, 0.9, float("nan")])
def test_invalid_share_is_refused(tmp_path: Path, share: float, persona_inbox) -> None:  # noqa: F811
    p, _ = persona_inbox
    with pytest.raises(ValueError):
        _cfg(tmp_path, p, replay_path=tmp_path / "x.jsonl", replay_share=share)


def test_a_share_without_a_pack_is_refused(tmp_path: Path, persona_inbox) -> None:  # noqa: F811
    p, _ = persona_inbox
    with pytest.raises(ValueError):
        _cfg(tmp_path, p, replay_share=0.2)
    assert isinstance(_cfg(tmp_path, p), NightConfig)

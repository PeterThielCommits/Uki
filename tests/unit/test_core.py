import dataclasses
import random

import numpy as np
import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.core.runid import config_hash, make_run_id
from uki.core.seeds import seed_everything
from uki.core.types import Author, Lang, Record, Source


def _record() -> Record:
    return Record(
        id="rec_0123456789abcdef",
        source=Source(type="txt", uri_hash="h", loc={"line": 1}),
        author=Author(role="user"),
        ts="2026-01-01T00:00:00Z",
        lang=Lang(primary="ru", script="cyrl"),
        text="привет",
    )


def test_record_is_frozen() -> None:
    rec = _record()
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.text = "x"  # type: ignore[misc]


def test_record_rejects_bad_id() -> None:
    with pytest.raises(UkiError) as exc:
        dataclasses.replace(_record(), id="bad")
    assert exc.value.code is ErrorCode.E_SCHEMA_INVALID


def test_record_round_trips_to_schema_dict() -> None:
    d = _record().to_dict()
    assert d["schema_version"] == 1
    assert d["source"]["type"] == "txt"
    assert Record.from_dict(d) == _record()


def test_error_message_never_contains_user_text() -> None:
    err = UkiError(ErrorCode.E_PARSE_FAILED, detail_counts={"bytes": 12})
    assert "секрет" not in str(err)
    assert "E_PARSE_FAILED" in str(err)


def test_error_rejects_string_details() -> None:
    with pytest.raises(TypeError):
        UkiError(ErrorCode.E_PARSE_FAILED, detail_counts={"text": "секрет"})  # type: ignore[dict-item]


def test_seed_everything_is_deterministic() -> None:
    seed_everything(42)
    a = (random.random(), float(np.random.rand()))
    seed_everything(42)
    b = (random.random(), float(np.random.rand()))
    assert a == b


def test_run_id_format_and_determinism() -> None:
    cfg = {"seed": 42, "suite": "pii"}
    rid = make_run_id(cfg, git_sha="abcdef1234", date="20261208")
    assert rid == f"20261208-abcdef1-{config_hash(cfg)[:6]}"
    assert make_run_id(cfg, git_sha="abcdef1234", date="20261208") == rid
    assert config_hash({"suite": "pii", "seed": 42}) == config_hash(cfg)


def test_uki_error_detail_keys_cannot_carry_text() -> None:
    import pytest

    from uki.core.errors import ErrorCode, UkiError

    with pytest.raises(TypeError) as e:
        UkiError(ErrorCode.E_BACKEND_ERROR, {"Иван +7 701 123 45 67": 1})
    assert "Иван" not in str(e.value)
    with pytest.raises(TypeError):
        UkiError(ErrorCode.E_BACKEND_ERROR, {"n": "text"})

"""M2 benchmark controls: Russian informal translit generator and the dev/test split discipline."""

import importlib.util
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from uki.lab.tokenization import ru_informal_translit

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("ru", "lat"),
    [("Привет, как дела?", "Privet, kak dela?"), ("Жёлтый щенок", "Zhyoltyy schenok"),
     ("Хорошо, объясню", "Khorosho, obyasnyu"), ("Цирк и чай", "Tsirk i chay")],
)  # fmt: skip
def test_ru_informal_translit(ru: str, lat: str) -> None:
    assert ru_informal_translit(ru) == lat


def test_ru_informal_translit_leaves_kazakh_and_latin_alone() -> None:
    assert ru_informal_translit("abc 12") == "abc 12"
    assert ru_informal_translit("қ") == "қ"


@pytest.fixture
def m2(monkeypatch: pytest.MonkeyPatch) -> Iterator[types.ModuleType]:
    """benchmarks/m2_langid.py without the lab extras (CI installs only [docs,dev]); every import is undone after."""
    before = set(sys.modules)
    monkeypatch.setitem(sys.modules, "huggingface_hub", MagicMock(name="huggingface_hub"))
    spec = importlib.util.spec_from_file_location("m2_langid_t", ROOT / "benchmarks" / "m2_langid.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pool = [f"sentence number {i} has six words" for i in range(50)]
    monkeypatch.setattr(mod, "_pool", lambda lang: pool)
    yield mod
    for name in set(sys.modules) - before:  # no stub-backed uki.lab.data may leak into other tests
        sys.modules.pop(name, None)


def test_dev_split_never_overlaps_the_test_sample(m2: types.ModuleType) -> None:
    mod = m2
    test, dev = mod.sentences("x", 20, 42, "test"), mod.sentences("x", 20, 42, "dev")
    assert len(test) == 20 and len(dev) == 20
    assert not set(test) & set(dev)


def test_test_split_is_the_original_sample(m2: types.ModuleType) -> None:
    import random

    mod = m2
    pool = mod._pool("x")
    assert mod.sentences("x", 20, 42) == random.Random(42).sample(pool, 20)

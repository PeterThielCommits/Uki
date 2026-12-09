"""FrozenMap: immutable, deep-copyable, picklable Mapping (review of 4198ae9: MappingProxyType broke deepcopy)."""

import copy
import pickle

import pytest

from uki.core.frozen import FrozenMap


def test_frozen_map_is_an_immutable_mapping() -> None:
    m = FrozenMap({"a": 1})
    assert m["a"] == 1 and len(m) == 1 and list(m) == ["a"] and dict(m) == {"a": 1} and "FrozenMap" in repr(m)
    with pytest.raises(TypeError):
        m["a"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        m._data = {}  # type: ignore[misc]


def test_frozen_map_copies_and_pickles() -> None:
    m = FrozenMap({"a": [1]})
    for c in (copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        assert c == m and isinstance(c, FrozenMap)


def test_frozen_map_hashes_and_hides_its_storage() -> None:
    assert hash(FrozenMap({"a": 1})) == hash(FrozenMap({"a": 1}))
    with pytest.raises(TypeError):
        FrozenMap({"a": 1})._data["b"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        hash(FrozenMap({"a": [1]}))  # unhashable values stay unhashable

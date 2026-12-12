"""Embedder registry, paired bootstrap and the bench query cache (ADR-0032)."""

from __future__ import annotations

import numpy as np
import pytest

from uki.eval.stats import paired_bootstrap
from uki.lab.candidates import DEFAULT_EMBEDDER, EMBEDDERS


def test_registry_pins_full_revisions_and_default_is_known() -> None:
    assert DEFAULT_EMBEDDER == "e5-base"  # ADR-0032
    for model_id, rev in EMBEDDERS.values():
        assert model_id.startswith("intfloat/multilingual-e5-") and len(rev) == 40 and int(rev, 16) >= 0


def test_paired_bootstrap_rejects_unpaired_and_is_deterministic() -> None:
    with pytest.raises(ValueError, match="paired"):
        paired_bootstrap([1.0], [1.0, 0.0], seed=42)
    with pytest.raises(ValueError, match="paired"):
        paired_bootstrap([], [], seed=42)
    a, b = [1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0]
    assert paired_bootstrap(a, b, seed=7) == paired_bootstrap(a, b, seed=7)
    r = paired_bootstrap(a, b, seed=7)
    assert r["diff"] == 0.5 and r["ci95"][0] <= 0.5 <= r["ci95"][1]  # type: ignore[index]


def test_cached_queries_embeds_each_query_once() -> None:
    pytest.importorskip("torch")
    from uki.lab.embedders import CachedQueries  # noqa: PLC0415

    class Fake:
        dim = 2
        calls: list[tuple[tuple[str, ...], str]] = []

        def embed(self, texts, kind):  # type: ignore[no-untyped-def]
            self.calls.append((tuple(texts), kind))
            return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)

    inner = Fake()
    emb = CachedQueries(inner)  # type: ignore[arg-type]
    first = emb.embed(["аб", "в", "аб"], "query")
    again = emb.embed(["в"], "query")
    emb.embed(["абв"], "passage")
    emb.embed(["абв"], "passage")
    assert first.tolist() == [[2.0, 1.0], [1.0, 1.0], [2.0, 1.0]] and again.tolist() == [[1.0, 1.0]]
    assert inner.calls == [
        (("аб", "в"), "query"),
        (("абв",), "passage"),
        (("абв",), "passage"),
    ]  # passages never cached
    assert emb.embed([], "query").shape == (0, 2)

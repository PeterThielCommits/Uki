"""I-1 runtime check: the data pipeline works with sockets disabled."""

import json
import socket

import pytest

from uki.dataset.build import BuildConfig, build_dataset
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.synth.personas import make_personas
from uki.synth.world import build_world


def test_pipeline_runs_with_sockets_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    p = make_personas(24, 42)[1]
    w = build_world(p, seed=42, n_messages=400)
    recs = import_bytes(
        "result.json", json.dumps(w.telegram, ensure_ascii=False).encode(), ImportContext(p.owner_tg_id, "x")
    ).records
    notes = [
        r for n in w.notes for r in import_bytes(n.name, n.text.encode(), ImportContext(p.owner_tg_id, "x")).records
    ]
    res = build_dataset(
        [*recs, *notes], BuildConfig(seed=1, min_tokens=100, other_names=tuple(c.name for c in p.contacts))
    )
    assert res.train

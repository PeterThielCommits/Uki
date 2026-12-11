"""Lab torch backend round trip on a tiny randomly initialised Qwen3 (no download): snapshot → new backend →
restore → step gives the identical loss (review M7)."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from uki.lab.torch_backend import TorchLoraBackend  # noqa: E402


def _model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)  # fmt: skip
    return transformers.Qwen3ForCausalLM(cfg)


ROWS = [[(i * 7 + j) % 64 for j in range(12)] for i in range(10)]


def test_snapshot_restore_continues_identically() -> None:
    a = TorchLoraBackend(_model(), ROWS, rank=4, seed=1)
    for _ in range(3):
        a.step()
    snap = a.snapshot()
    expected = [a.step() for _ in range(3)]
    b = TorchLoraBackend(_model(), ROWS, rank=4, seed=1)
    b.restore(snap)
    assert b.global_step == 3
    assert [b.step() for _ in range(3)] == expected


def test_restore_rejects_foreign_adapter() -> None:
    a = TorchLoraBackend(_model(), ROWS, rank=4, seed=1)
    b = TorchLoraBackend(_model(), ROWS, rank=2, seed=1)
    snap = dict(a.snapshot())
    from safetensors.torch import load, save

    t = load(snap["adapter.safetensors"])
    t["extra"] = torch.zeros(1)
    snap["adapter.safetensors"] = save(t, metadata={"step": "0", "tokens": "0", "opt_steps": "{}"})
    with pytest.raises(ValueError):
        b.restore(snap)


# --- review LOW items ------------------------------------------------------------------------------------------------
def test_backend_does_not_touch_the_callers_global_rng() -> None:
    m = _model()
    torch.manual_seed(123)
    expected = torch.rand(4)
    torch.manual_seed(123)
    be = TorchLoraBackend(m, ROWS, rank=4, seed=1)
    be.step()
    assert torch.equal(torch.rand(4), expected)


def test_losses_do_not_depend_on_the_callers_rng_state() -> None:
    torch.manual_seed(5)
    a = [TorchLoraBackend(_model(), ROWS, rank=4, seed=1).step()]
    torch.manual_seed(999)
    b = [TorchLoraBackend(_model(), ROWS, rank=4, seed=1).step()]
    assert a == b


def test_learning_rate_travels_with_the_snapshot() -> None:
    a = TorchLoraBackend(_model(), ROWS, rank=4, seed=1, lr=3e-4)
    a.step()
    snap = a.snapshot()
    b = TorchLoraBackend(_model(), ROWS, rank=4, seed=1, lr=1e-4)
    with pytest.raises(ValueError):
        b.restore(snap)  # resuming with another schedule would silently fork the run
    c = TorchLoraBackend(_model(), ROWS, rank=4, seed=1, lr=3e-4)
    c.restore(snap)
    assert c.opt.param_groups[0]["lr"] == 3e-4


# --- snapshots are byte-canonical (a resumed adapter must hash like an unbroken one) ------------------------------------
def test_equal_states_give_equal_snapshot_bytes() -> None:
    a = TorchLoraBackend(_model(), ROWS, rank=4, seed=1)
    b = TorchLoraBackend(_model(), ROWS, rank=4, seed=1)
    for _ in range(3):
        a.step()
        b.step()
    for _ in range(5):  # safetensors orders `__metadata__` by hash: several snapshots would catch it
        assert a.snapshot() == b.snapshot()


def test_legacy_snapshot_with_metadata_inside_restores() -> None:
    from safetensors.torch import load, save

    a = TorchLoraBackend(_model(), ROWS, rank=4, seed=1)
    a.step()
    snap = dict(a.snapshot())
    meta = json.loads(snap.pop("meta.json"))
    snap["adapter.safetensors"] = save(load(snap["adapter.safetensors"]), metadata=meta)
    b = TorchLoraBackend(_model(), ROWS, rank=4, seed=1)
    b.restore(snap)
    assert b.global_step == 1 and b.snapshot() == a.snapshot()

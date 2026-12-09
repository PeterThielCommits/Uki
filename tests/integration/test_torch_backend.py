"""Lab torch backend round trip on a tiny randomly initialised Qwen3 (no download): snapshot → new backend →
restore → step gives the identical loss (review M7)."""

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
